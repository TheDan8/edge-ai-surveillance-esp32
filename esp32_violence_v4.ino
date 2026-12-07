/*
  ESP32-S3 N16R8 - V4 Edge AI Violence Detector
  ==============================================

  FEATURES
  - Color QVGA JPEG live stream (320x240)
  - 10-frame temporal AI input
  - 96x96 grayscale is used ONLY internally for the trained model
  - 440 ms AI sampling interval (~3.96 s temporal span)
  - Full INT8 TensorFlow Lite Micro inference on ESP32-S3
  - 3 consecutive positive predictions required for an alert
  - Captures the color JPEG frame associated with a confirmed alert
  - Browser can save alert snapshots directly on the viewing PC/device

  REQUIRED FILES IN THE SAME ARDUINO SKETCH FOLDER
  -------------------------------------------------
  1. esp32_violence_v4_color_stream.ino
  2. board_config.h
  3. model_data.h   <-- V4 INT8 model_data.h

  V4 model expected input:
      [1, 96, 96, 10] INT8

  IMPORTANT
  - Use Arduino ESP32 Core 3.3.12.
  - Do NOT reinstall TFLiteMicro_ArduinoESP32S3.
  - This sketch uses Espressif's bundled TensorFlow Lite Micro.
*/

#include <Arduino.h>
#include <WiFi.h>
#include <math.h>

#include "esp_camera.h"
#include "esp_heap_caps.h"
#include "esp_http_server.h"
#include "esp_timer.h"
#include "img_converters.h"

#include "freertos/FreeRTOS.h"
#include "freertos/task.h"
#include "freertos/semphr.h"

#include "tensorflow/lite/micro/micro_interpreter.h"
#include "tensorflow/lite/micro/micro_mutable_op_resolver.h"
#include "tensorflow/lite/micro/system_setup.h"
#include "tensorflow/lite/schema/schema_generated.h"

#include "board_config.h"
#include "model_data.h"

// ============================================================
// WIFI
// ============================================================

const char* WIFI_SSID = "YOUR_WIFI_NAME";
const char* WIFI_PASSWORD = "YOUR_WIFI_PASSWORD";

constexpr unsigned long WIFI_TIMEOUT_MS = 60000;

// ============================================================
// CAMERA / STREAM
// ============================================================

constexpr int CAMERA_W = 320;
constexpr int CAMERA_H = 240;

// Large enough for normal QVGA JPEG frames.
constexpr size_t MAX_JPEG_BYTES = 200 * 1024;

// Small delay keeps capture responsive without monopolizing CPU.
constexpr unsigned long CAMERA_TASK_DELAY_MS = 30;

// ============================================================
// V4 MODEL SETTINGS
// ============================================================

constexpr int MODEL_W = 96;
constexpr int MODEL_H = 96;
constexpr int MODEL_FRAMES = 10;

constexpr int FRAME_PIXELS = MODEL_W * MODEL_H;
constexpr int MODEL_INPUT_ELEMENTS =
    MODEL_W * MODEL_H * MODEL_FRAMES;

// 9 gaps * 440 ms = 3960 ms temporal span.
constexpr unsigned long SAMPLE_INTERVAL_MS = 440;

constexpr float VIOLENCE_THRESHOLD = 0.50f;
constexpr int REQUIRED_CONSECUTIVE = 3;

// Prevent repeated snapshots every 1.3 s during one continuous event.
constexpr unsigned long ALERT_COOLDOWN_MS = 5000;

// Your N16R8 has enough PSRAM for this.
constexpr size_t TENSOR_ARENA_SIZE = 2 * 1024 * 1024;

// ============================================================
// TFLITE GLOBALS
// ============================================================

const tflite::Model* model = nullptr;
tflite::MicroInterpreter* interpreter = nullptr;

TfLiteTensor* input = nullptr;
TfLiteTensor* output = nullptr;

uint8_t* tensorArena = nullptr;

// ============================================================
// AI BUFFERS
// ============================================================

// 10 x 96 x 96 grayscale temporal history.
uint8_t* frameHistory = nullptr;

// JPEG copied from the capture task for AI processing.
uint8_t* aiJpegBuffer = nullptr;

// Full QVGA RGB888 decode buffer.
uint8_t* rgbBuffer = nullptr;

int writeIndex = 0;
int capturedFrames = 0;

// ============================================================
// STREAM BUFFERS
// ============================================================

// Latest native color JPEG from OV2640.
uint8_t* latestJpeg = nullptr;
size_t latestJpegLen = 0;
uint32_t latestJpegSequence = 0;
bool latestJpegReady = false;

// Last confirmed violence snapshot.
uint8_t* alertJpeg = nullptr;
size_t alertJpegLen = 0;
uint32_t alertEventId = 0;
bool alertSnapshotReady = false;

SemaphoreHandle_t latestJpegMutex = nullptr;
SemaphoreHandle_t alertJpegMutex = nullptr;
SemaphoreHandle_t stateMutex = nullptr;

// ============================================================
// STATE
// ============================================================

float lastNormalScore = 0.0f;
float lastViolenceScore = 0.0f;

float lastDecodeResizeMs = 0.0f;
float lastQuantizeMs = 0.0f;
float lastInferenceMs = 0.0f;

int violenceStreak = 0;
int lastPublishedStreak = 0;

bool lastPredictionViolence = false;

uint32_t inferenceCount = 0;
uint32_t alertCount = 0;

unsigned long lastAlertMs = 0;

// Camera FPS stats.
uint32_t captureFrameCounter = 0;
float captureFps = 0.0f;
unsigned long fpsWindowStartMs = 0;

// ============================================================
// HTTP SERVERS
// ============================================================

httpd_handle_t dashboardHttpd = nullptr;
httpd_handle_t streamHttpd = nullptr;

#define PART_BOUNDARY "123456789000000000000987654321"

static const char* STREAM_CONTENT_TYPE =
    "multipart/x-mixed-replace;boundary=" PART_BOUNDARY;

static const char* STREAM_BOUNDARY =
    "\r\n--" PART_BOUNDARY "\r\n";

static const char* STREAM_PART =
    "Content-Type: image/jpeg\r\n"
    "Content-Length: %u\r\n\r\n";

// ============================================================
// DASHBOARD
// ============================================================

static const char DASHBOARD_HTML[] PROGMEM = R"HTML(
<!doctype html>
<html>
<head>
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>ESP32-S3 Edge AI Surveillance</title>
<style>
body{
  margin:0;
  background:#111;
  color:#eee;
  font-family:Arial,sans-serif
}
main{
  max-width:820px;
  margin:auto;
  padding:18px
}
h1{
  font-size:22px;
  margin:0 0 14px
}
.camera{
  background:#000;
  padding:10px;
  border-radius:12px;
  text-align:center
}
#stream{
  width:min(100%,720px);
  border-radius:8px;
  display:block;
  margin:auto
}
#state{
  padding:12px;
  border-radius:10px;
  margin-top:12px;
  font-weight:700;
  text-align:center;
  background:#18351f
}
#state.violence{
  background:#681919
}
.grid{
  display:grid;
  grid-template-columns:repeat(2,minmax(0,1fr));
  gap:10px;
  margin-top:12px
}
.card{
  background:#1e1e1e;
  padding:14px;
  border-radius:10px
}
.name{
  color:#aaa;
  font-size:13px
}
.value{
  font-size:23px;
  font-weight:700;
  margin-top:4px
}
button{
  margin-top:12px;
  padding:11px 15px;
  border:0;
  border-radius:8px;
  font-size:14px;
  cursor:pointer
}
.small{
  color:#aaa;
  font-size:13px;
  margin-top:10px;
  line-height:1.5
}
@media(max-width:520px){
  .grid{grid-template-columns:1fr}
}
</style>
</head>

<body>
<main>
<h1>ESP32-S3 V4 Edge AI Surveillance</h1>

<div class="camera">
  <img id="stream" alt="ESP32 color stream">
</div>

<div id="state">WAITING FOR AI...</div>

<div class="grid">
  <div class="card">
    <div class="name">Normal</div>
    <div id="normal" class="value">--</div>
  </div>

  <div class="card">
    <div class="name">Violence</div>
    <div id="violence" class="value">--</div>
  </div>

  <div class="card">
    <div class="name">Inference</div>
    <div id="inference" class="value">--</div>
  </div>

  <div class="card">
    <div class="name">Camera FPS</div>
    <div id="fps" class="value">--</div>
  </div>

  <div class="card">
    <div class="name">Alerts</div>
    <div id="alerts" class="value">0</div>
  </div>

  <div class="card">
    <div class="name">10-frame span</div>
    <div class="value">3.96 s</div>
  </div>
</div>

<button id="folderButton">Choose Snapshot Folder</button>

<div class="small" id="folderStatus">
No snapshot folder selected. Alert images will not be saved automatically yet.
</div>

<div class="small" id="details">Connecting...</div>
</main>

<script>
const streamEl = document.getElementById("stream");
const stateEl = document.getElementById("state");
const normalEl = document.getElementById("normal");
const violenceEl = document.getElementById("violence");
const inferenceEl = document.getElementById("inference");
const fpsEl = document.getElementById("fps");
const alertsEl = document.getElementById("alerts");
const detailsEl = document.getElementById("details");
const folderButton = document.getElementById("folderButton");
const folderStatus = document.getElementById("folderStatus");

streamEl.src = "http://" + location.hostname + ":81/stream";

let snapshotDirectory = null;
let lastSavedEvent = 0;

folderButton.addEventListener("click", async () => {
  if (!window.showDirectoryPicker) {
    folderStatus.textContent =
      "This browser cannot choose a folder directly. Chrome or Edge desktop is recommended.";
    return;
  }

  try {
    snapshotDirectory = await window.showDirectoryPicker({
      mode: "readwrite"
    });

    folderStatus.textContent =
      "Snapshot folder selected. Confirmed violence frames will be saved here automatically.";
  } catch (e) {
    folderStatus.textContent = "Folder selection cancelled.";
  }
});

async function saveSnapshot(eventId) {
  try {
    const response = await fetch(
      "/snapshot?event=" + eventId + "&t=" + Date.now(),
      { cache: "no-store" }
    );

    if (!response.ok) {
      throw new Error("Snapshot HTTP " + response.status);
    }

    const blob = await response.blob();

    const filename =
      "violence_event_" +
      String(eventId).padStart(5, "0") +
      "_" +
      new Date().toISOString().replaceAll(":", "-") +
      ".jpg";

    if (snapshotDirectory) {
      const handle = await snapshotDirectory.getFileHandle(
        filename,
        { create: true }
      );

      const writable = await handle.createWritable();
      await writable.write(blob);
      await writable.close();

      folderStatus.textContent =
        "Saved " + filename;
    } else {
      folderStatus.textContent =
        "Violence snapshot available, but no folder is selected.";
    }

    lastSavedEvent = eventId;

  } catch (e) {
    folderStatus.textContent =
      "Snapshot save failed: " + e.message;
  }
}

async function updateStatus() {
  try {
    const response = await fetch(
      "/status?t=" + Date.now(),
      { cache: "no-store" }
    );

    const d = await response.json();

    normalEl.textContent =
      (d.normal * 100).toFixed(1) + "%";

    violenceEl.textContent =
      (d.violence * 100).toFixed(1) + "%";

    inferenceEl.textContent =
      d.inference_ms.toFixed(1) + " ms";

    fpsEl.textContent =
      d.camera_fps.toFixed(1);

    alertsEl.textContent =
      d.alerts;

    if (d.is_violence) {
      stateEl.textContent =
        "VIOLENCE — confirmation " +
        d.streak + "/" + d.required;

      stateEl.className = "violence";
    } else {
      stateEl.textContent = "NORMAL";
      stateEl.className = "";
    }

    detailsEl.textContent =
      "Decode+resize: " +
      d.decode_resize_ms.toFixed(1) +
      " ms | Quantize: " +
      d.quantize_ms.toFixed(1) +
      " ms | Inferences: " +
      d.inferences +
      " | Threshold: " +
      d.threshold.toFixed(2);

    if (
      d.snapshot_ready &&
      d.alert_event > 0 &&
      d.alert_event > lastSavedEvent
    ) {
      await saveSnapshot(d.alert_event);
    }

  } catch (e) {
    detailsEl.textContent =
      "ESP32 connection lost. Retrying...";
  }
}

updateStatus();
setInterval(updateStatus, 500);
</script>
</body>
</html>
)HTML";

// ============================================================
// HELPERS
// ============================================================

void haltForever(const char* message) {
  Serial.println();
  Serial.println(message);

  while (true) {
    delay(1000);
  }
}

void printMemory(const char* stage) {
  Serial.println();
  Serial.printf("---- %s ----\n", stage);
  Serial.printf("Free heap : %u bytes\n", ESP.getFreeHeap());
  Serial.printf("PSRAM size: %u bytes\n", ESP.getPsramSize());
  Serial.printf("Free PSRAM: %u bytes\n", ESP.getFreePsram());
}

// ============================================================
// MODEL QUANTIZATION
// ============================================================

int8_t quantizePixel(uint8_t pixel) {
  // V4 input:
  // scale ~= 1 / 255
  // zero point = -128
  const float expectedScale = 1.0f / 255.0f;

  if (
      input->params.zero_point == -128 &&
      fabsf(input->params.scale - expectedScale) < 0.000001f
  ) {
    return static_cast<int8_t>(
        static_cast<int16_t>(pixel) - 128
    );
  }

  const float normalized =
      static_cast<float>(pixel) / 255.0f;

  int32_t q =
      static_cast<int32_t>(
          lroundf(normalized / input->params.scale)
      ) +
      input->params.zero_point;

  if (q < -128) q = -128;
  if (q > 127) q = 127;

  return static_cast<int8_t>(q);
}

float dequantizeOutput(int8_t q) {
  return (
      static_cast<int32_t>(q) -
      output->params.zero_point
  ) *
  output->params.scale;
}

// ============================================================
// CAMERA
// ============================================================

bool initCamera() {
  camera_config_t config = {};

  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer = LEDC_TIMER_0;

  config.pin_d0 = Y2_GPIO_NUM;
  config.pin_d1 = Y3_GPIO_NUM;
  config.pin_d2 = Y4_GPIO_NUM;
  config.pin_d3 = Y5_GPIO_NUM;
  config.pin_d4 = Y6_GPIO_NUM;
  config.pin_d5 = Y7_GPIO_NUM;
  config.pin_d6 = Y8_GPIO_NUM;
  config.pin_d7 = Y9_GPIO_NUM;

  config.pin_xclk = XCLK_GPIO_NUM;
  config.pin_pclk = PCLK_GPIO_NUM;
  config.pin_vsync = VSYNC_GPIO_NUM;
  config.pin_href = HREF_GPIO_NUM;

  config.pin_sccb_sda = SIOD_GPIO_NUM;
  config.pin_sccb_scl = SIOC_GPIO_NUM;

  config.pin_pwdn = PWDN_GPIO_NUM;
  config.pin_reset = RESET_GPIO_NUM;

  config.xclk_freq_hz = 20000000;

  // COLOR STREAM:
  config.pixel_format = PIXFORMAT_JPEG;
  config.frame_size = FRAMESIZE_QVGA;   // 320x240
  config.jpeg_quality = 12;

  // Native JPEG + double buffering improves streaming.
  config.fb_count = 2;
  config.fb_location = CAMERA_FB_IN_PSRAM;
  config.grab_mode = CAMERA_GRAB_LATEST;

  const esp_err_t err =
      esp_camera_init(&config);

  if (err != ESP_OK) {
    Serial.printf(
        "Camera init failed: 0x%x\n",
        static_cast<unsigned int>(err)
    );

    return false;
  }

  Serial.println(
      "Camera ready: 320x240 COLOR JPEG"
  );

  return true;
}

// ============================================================
// TFLITE MICRO
// ============================================================

bool initModel() {
  tflite::InitializeTarget();

  model =
      tflite::GetModel(
          violence_detector_int8_tflite
      );

  if (!model) {
    Serial.println("GetModel() failed.");
    return false;
  }

  if (
      model->version() !=
      TFLITE_SCHEMA_VERSION
  ) {
    Serial.printf(
        "Schema mismatch: model=%d runtime=%d\n",
        model->version(),
        TFLITE_SCHEMA_VERSION
    );

    return false;
  }

  tensorArena =
      static_cast<uint8_t*>(
          heap_caps_malloc_prefer(
              TENSOR_ARENA_SIZE,
              2,
              MALLOC_CAP_SPIRAM |
                  MALLOC_CAP_8BIT,
              MALLOC_CAP_INTERNAL |
                  MALLOC_CAP_8BIT
          )
      );

  if (!tensorArena) {
    Serial.println(
        "Tensor arena allocation failed."
    );

    return false;
  }

  static
  tflite::MicroMutableOpResolver<11>
      resolver;

  if (resolver.AddConv2D() != kTfLiteOk) return false;
  if (resolver.AddDepthwiseConv2D() != kTfLiteOk) return false;
  if (resolver.AddMean() != kTfLiteOk) return false;
  if (resolver.AddFullyConnected() != kTfLiteOk) return false;
  if (resolver.AddSoftmax() != kTfLiteOk) return false;
  if (resolver.AddReshape() != kTfLiteOk) return false;
  if (resolver.AddQuantize() != kTfLiteOk) return false;
  if (resolver.AddDequantize() != kTfLiteOk) return false;
  if (resolver.AddRelu6() != kTfLiteOk) return false;
  if (resolver.AddAdd() != kTfLiteOk) return false;
  if (resolver.AddMul() != kTfLiteOk) return false;

  static
  tflite::MicroInterpreter
      staticInterpreter(
          model,
          resolver,
          tensorArena,
          TENSOR_ARENA_SIZE
      );

  interpreter =
      &staticInterpreter;

  Serial.println(
      "Allocating model tensors..."
  );

  if (
      interpreter->AllocateTensors() !=
      kTfLiteOk
  ) {
    Serial.println(
        "AllocateTensors() FAILED."
    );

    return false;
  }

  input = interpreter->input(0);
  output = interpreter->output(0);

  if (!input || !output) {
    return false;
  }

  Serial.printf(
      "Tensor arena used: %u bytes\n",
      static_cast<unsigned int>(
          interpreter->arena_used_bytes()
      )
  );

  Serial.printf(
      "Input scale=%.9f zero=%d\n",
      input->params.scale,
      input->params.zero_point
  );

  Serial.printf(
      "Output scale=%.9f zero=%d\n",
      output->params.scale,
      output->params.zero_point
  );

  Serial.print("Input shape: ");

  for (
      int i = 0;
      i < input->dims->size;
      i++
  ) {
    Serial.print(
        input->dims->data[i]
    );

    if (
        i <
        input->dims->size - 1
    ) {
      Serial.print(" x ");
    }
  }

  Serial.println();

  if (
      input->type != kTfLiteInt8 ||
      output->type != kTfLiteInt8
  ) {
    Serial.println(
        "ERROR: V4 tensors must be INT8."
    );

    return false;
  }

  if (
      input->dims->size != 4 ||
      input->dims->data[0] != 1 ||
      input->dims->data[1] != MODEL_H ||
      input->dims->data[2] != MODEL_W ||
      input->dims->data[3] != MODEL_FRAMES
  ) {
    Serial.println(
        "ERROR: expected V4 input 1 x 96 x 96 x 10."
    );

    return false;
  }

  if (
      input->bytes <
      MODEL_INPUT_ELEMENTS
  ) {
    Serial.println(
        "ERROR: model input tensor too small."
    );

    return false;
  }

  return true;
}

// ============================================================
// MEMORY
// ============================================================

bool initBuffers() {
  const size_t historyBytes =
      static_cast<size_t>(
          FRAME_PIXELS
      ) *
      MODEL_FRAMES;

  frameHistory =
      static_cast<uint8_t*>(
          heap_caps_malloc(
              historyBytes,
              MALLOC_CAP_SPIRAM |
                  MALLOC_CAP_8BIT
          )
      );

  aiJpegBuffer =
      static_cast<uint8_t*>(
          heap_caps_malloc(
              MAX_JPEG_BYTES,
              MALLOC_CAP_SPIRAM |
                  MALLOC_CAP_8BIT
          )
      );

  latestJpeg =
      static_cast<uint8_t*>(
          heap_caps_malloc(
              MAX_JPEG_BYTES,
              MALLOC_CAP_SPIRAM |
                  MALLOC_CAP_8BIT
          )
      );

  alertJpeg =
      static_cast<uint8_t*>(
          heap_caps_malloc(
              MAX_JPEG_BYTES,
              MALLOC_CAP_SPIRAM |
                  MALLOC_CAP_8BIT
          )
      );

  rgbBuffer =
      static_cast<uint8_t*>(
          heap_caps_malloc(
              CAMERA_W *
              CAMERA_H *
              3,
              MALLOC_CAP_SPIRAM |
                  MALLOC_CAP_8BIT
          )
      );

  if (
      !frameHistory ||
      !aiJpegBuffer ||
      !latestJpeg ||
      !alertJpeg ||
      !rgbBuffer
  ) {
    Serial.println(
        "One or more PSRAM buffer allocations failed."
    );

    return false;
  }

  memset(
      frameHistory,
      0,
      historyBytes
  );

  latestJpegMutex =
      xSemaphoreCreateMutex();

  alertJpegMutex =
      xSemaphoreCreateMutex();

  stateMutex =
      xSemaphoreCreateMutex();

  if (
      !latestJpegMutex ||
      !alertJpegMutex ||
      !stateMutex
  ) {
    Serial.println(
        "Mutex creation failed."
    );

    return false;
  }

  Serial.printf(
      "10-frame history: %u bytes\n",
      static_cast<unsigned int>(
          historyBytes
      )
  );

  return true;
}

uint8_t* frameSlot(int slot) {
  return (
      frameHistory +
      static_cast<size_t>(slot) *
      FRAME_PIXELS
  );
}

// ============================================================
// JPEG -> 96x96 GRAYSCALE
// ============================================================

bool jpegToGray96(
    const uint8_t* jpeg,
    size_t jpegLen,
    uint8_t* grayOut
) {
  /*
    Decode the COLOR JPEG into RGB888.
    The browser stream remains color.
    Grayscale exists only here because V4 was trained in grayscale.
  */
  const bool decoded =
      fmt2rgb888(
          jpeg,
          jpegLen,
          PIXFORMAT_JPEG,
          rgbBuffer
      );

  if (!decoded) {
    return false;
  }

  /*
    Area-style downsampling from 320x240 -> 96x96.
    This is closer to cv2.INTER_AREA than nearest-neighbor resizing.
  */
  for (
      int dy = 0;
      dy < MODEL_H;
      dy++
  ) {
    int sy0 =
        (dy * CAMERA_H) /
        MODEL_H;

    int sy1 =
        ((dy + 1) * CAMERA_H) /
        MODEL_H;

    if (sy1 <= sy0) {
      sy1 = sy0 + 1;
    }

    if (sy1 > CAMERA_H) {
      sy1 = CAMERA_H;
    }

    for (
        int dx = 0;
        dx < MODEL_W;
        dx++
    ) {
      int sx0 =
          (dx * CAMERA_W) /
          MODEL_W;

      int sx1 =
          ((dx + 1) * CAMERA_W) /
          MODEL_W;

      if (sx1 <= sx0) {
        sx1 = sx0 + 1;
      }

      if (sx1 > CAMERA_W) {
        sx1 = CAMERA_W;
      }

      uint32_t graySum = 0;
      uint32_t count = 0;

      for (
          int sy = sy0;
          sy < sy1;
          sy++
      ) {
        const uint8_t* row =
            rgbBuffer +
            static_cast<size_t>(
                sy
            ) *
            CAMERA_W *
            3;

        for (
            int sx = sx0;
            sx < sx1;
            sx++
        ) {
          const uint8_t* p =
              row +
              sx * 3;

          const uint8_t r = p[0];
          const uint8_t g = p[1];
          const uint8_t b = p[2];

          // Integer approximation of:
          // 0.299R + 0.587G + 0.114B
          const uint8_t gray =
              static_cast<uint8_t>(
                  (
                    77 * r +
                    150 * g +
                    29 * b
                  ) >>
                  8
              );

          graySum += gray;
          count++;
        }
      }

      grayOut[
          dy * MODEL_W + dx
      ] =
          static_cast<uint8_t>(
              graySum /
              max(
                  static_cast<uint32_t>(1),
                  count
              )
          );
    }
  }

  return true;
}

// ============================================================
// BUILD [1,96,96,10] MODEL INPUT
// ============================================================

void fillModelInput() {
  /*
    writeIndex points to the oldest frame once the ring is full.

    TFLite layout:
      [1][96][96][10]

    Temporal channels:
      0 = oldest
      9 = newest
  */
  for (
      int y = 0;
      y < MODEL_H;
      y++
  ) {
    for (
        int x = 0;
        x < MODEL_W;
        x++
    ) {
      const int pixelIndex =
          y * MODEL_W + x;

      for (
          int t = 0;
          t < MODEL_FRAMES;
          t++
      ) {
        const int ringSlot =
            (
              writeIndex + t
            ) %
            MODEL_FRAMES;

        const uint8_t pixel =
            frameSlot(
                ringSlot
            )[pixelIndex];

        const int tensorIndex =
            y *
            MODEL_W *
            MODEL_FRAMES +
            x *
            MODEL_FRAMES +
            t;

        input
            ->data
            .int8[tensorIndex] =
            quantizePixel(pixel);
      }
    }
  }
}

// ============================================================
// ALERT SNAPSHOT
// ============================================================

void captureAlertSnapshot(
    const uint8_t* jpeg,
    size_t jpegLen
) {
  if (
      jpegLen == 0 ||
      jpegLen > MAX_JPEG_BYTES
  ) {
    return;
  }

  if (
      xSemaphoreTake(
          alertJpegMutex,
          pdMS_TO_TICKS(100)
      ) ==
      pdTRUE
  ) {
    memcpy(
        alertJpeg,
        jpeg,
        jpegLen
    );

    alertJpegLen =
        jpegLen;

    alertEventId++;

    alertSnapshotReady =
        true;

    xSemaphoreGive(
        alertJpegMutex
    );
  }
}

// ============================================================
// CAMERA CAPTURE TASK
// ============================================================

void cameraTask(void* parameter) {
  fpsWindowStartMs = millis();

  while (true) {
    camera_fb_t* fb =
        esp_camera_fb_get();

    if (!fb) {
      Serial.println(
          "Camera capture failed."
      );

      vTaskDelay(
          pdMS_TO_TICKS(20)
      );

      continue;
    }

    if (
        fb->format ==
            PIXFORMAT_JPEG &&
        fb->len > 0 &&
        fb->len <=
            MAX_JPEG_BYTES
    ) {
      if (
          xSemaphoreTake(
              latestJpegMutex,
              pdMS_TO_TICKS(30)
          ) ==
          pdTRUE
      ) {
        memcpy(
            latestJpeg,
            fb->buf,
            fb->len
        );

        latestJpegLen =
            fb->len;

        latestJpegSequence++;

        latestJpegReady =
            true;

        xSemaphoreGive(
            latestJpegMutex
        );
      }

      captureFrameCounter++;

      const unsigned long now =
          millis();

      const unsigned long elapsed =
          now -
          fpsWindowStartMs;

      if (
          elapsed >=
          1000
      ) {
        captureFps =
            captureFrameCounter *
            1000.0f /
            elapsed;

        captureFrameCounter = 0;

        fpsWindowStartMs =
            now;

        static uint8_t heartbeatDivider = 0;
        heartbeatDivider++;

        if (heartbeatDivider >= 2) {
          heartbeatDivider = 0;

          Serial.printf(
              "Camera OK | FPS=%.1f | JPEG=%u bytes | seq=%u\n",
              captureFps,
              static_cast<unsigned int>(latestJpegLen),
              static_cast<unsigned int>(latestJpegSequence)
          );
        }
      }
    } else if (
        fb->len >
        MAX_JPEG_BYTES
    ) {
      Serial.printf(
          "JPEG too large: %u bytes\n",
          static_cast<unsigned int>(
              fb->len
          )
      );
    }

    esp_camera_fb_return(
        fb
    );

    vTaskDelay(
        pdMS_TO_TICKS(
            CAMERA_TASK_DELAY_MS
        )
    );
  }
}

// ============================================================
// AI TASK
// ============================================================

void aiTask(void* parameter) {
  unsigned long lastSampleMs =
      millis();

  while (true) {
    const unsigned long now =
        millis();

    if (
        now - lastSampleMs <
        SAMPLE_INTERVAL_MS
    ) {
      vTaskDelay(
          pdMS_TO_TICKS(5)
      );

      continue;
    }

    lastSampleMs =
        now;

    size_t jpegLen = 0;

    if (
      xSemaphoreTake(
          latestJpegMutex,
          pdMS_TO_TICKS(100)
      ) ==
      pdTRUE
    ) {
      if (
          latestJpegReady &&
          latestJpegLen > 0 &&
          latestJpegLen <=
              MAX_JPEG_BYTES
      ) {
        jpegLen =
            latestJpegLen;

        memcpy(
            aiJpegBuffer,
            latestJpeg,
            jpegLen
        );
      }

      xSemaphoreGive(
          latestJpegMutex
      );
    }

    if (
        jpegLen == 0
    ) {
      continue;
    }

    const int64_t decodeStartUs =
        esp_timer_get_time();

    uint8_t* destination =
        frameSlot(
            writeIndex
        );

    if (
        !jpegToGray96(
            aiJpegBuffer,
            jpegLen,
            destination
        )
    ) {
      Serial.println(
          "JPEG decode/resize failed."
      );

      continue;
    }

    const int64_t decodeUs =
        esp_timer_get_time() -
        decodeStartUs;

    writeIndex =
        (
          writeIndex + 1
        ) %
        MODEL_FRAMES;

    if (
        capturedFrames <
        MODEL_FRAMES
    ) {
      capturedFrames++;
    }

    if (
        capturedFrames <
        MODEL_FRAMES
    ) {
      Serial.printf(
          "AI warm-up %d/%d\n",
          capturedFrames,
          MODEL_FRAMES
      );

      continue;
    }

    const int64_t quantStartUs =
        esp_timer_get_time();

    fillModelInput();

    const int64_t quantUs =
        esp_timer_get_time() -
        quantStartUs;

    const int64_t inferStartUs =
        esp_timer_get_time();

    const TfLiteStatus status =
        interpreter->Invoke();

    const int64_t inferUs =
        esp_timer_get_time() -
        inferStartUs;

    if (
        status !=
        kTfLiteOk
    ) {
      Serial.println(
          "Invoke() FAILED."
      );

      continue;
    }

    const float normal =
        dequantizeOutput(
            output
                ->data
                .int8[0]
        );

    const float violence =
        dequantizeOutput(
            output
                ->data
                .int8[1]
        );

    const bool detected =
        violence >=
        VIOLENCE_THRESHOLD;

    if (detected) {
      violenceStreak++;
    } else {
      violenceStreak = 0;
    }

    bool alertTriggered =
        false;

    const unsigned long currentMs =
        millis();

    if (
        violenceStreak >=
            REQUIRED_CONSECUTIVE &&
        (
          lastAlertMs == 0 ||
          currentMs -
              lastAlertMs >=
              ALERT_COOLDOWN_MS
        )
    ) {
      alertTriggered =
          true;

      lastAlertMs =
          currentMs;

      captureAlertSnapshot(
          aiJpegBuffer,
          jpegLen
      );

      alertCount++;
    }

    if (
        xSemaphoreTake(
            stateMutex,
            pdMS_TO_TICKS(50)
        ) ==
        pdTRUE
    ) {
      lastNormalScore =
          normal;

      lastViolenceScore =
          violence;

      lastDecodeResizeMs =
          static_cast<float>(
              decodeUs
          ) /
          1000.0f;

      lastQuantizeMs =
          static_cast<float>(
              quantUs
          ) /
          1000.0f;

      lastInferenceMs =
          static_cast<float>(
              inferUs
          ) /
          1000.0f;

      lastPredictionViolence =
          detected;

      lastPublishedStreak =
          violenceStreak;

      inferenceCount++;

      xSemaphoreGive(
          stateMutex
      );
    }

    Serial.printf(
        "Normal=%.4f | "
        "Violence=%.4f | "
        "%s | "
        "streak=%d/%d | "
        "decode+resize=%.2fms | "
        "quant=%.2fms | "
        "infer=%.2fms\n",

        normal,

        violence,

        detected
            ? "VIOLENCE"
            : "NORMAL",

        violenceStreak,

        REQUIRED_CONSECUTIVE,

        static_cast<float>(
            decodeUs
        ) /
        1000.0f,

        static_cast<float>(
            quantUs
        ) /
        1000.0f,

        static_cast<float>(
            inferUs
        ) /
        1000.0f
    );

    if (
        alertTriggered
    ) {
      Serial.println();
      Serial.println(
          ">>> ALERT: VIOLENT ACTIVITY DETECTED <<<"
      );

      Serial.printf(
          "Snapshot event: %u\n",
          static_cast<unsigned int>(
              alertEventId
          )
      );

      Serial.println();
    }

    /*
      Don't reset the streak here.
      It will naturally reset when the scene returns below threshold.
      ALERT_COOLDOWN_MS prevents snapshot spam.
    */
  }
}

// ============================================================
// WIFI
// ============================================================

bool connectWiFi() {
  Serial.printf(
      "\nConnecting to Wi-Fi: %s\n",
      WIFI_SSID
  );

  WiFi.mode(
      WIFI_STA
  );

  WiFi.setSleep(
      false
  );

  WiFi.begin(
      WIFI_SSID,
      WIFI_PASSWORD
  );

  const unsigned long start =
      millis();

  while (
      WiFi.status() !=
      WL_CONNECTED
  ) {
    if (
        millis() - start >
        WIFI_TIMEOUT_MS
    ) {
      Serial.println(
          "\nWi-Fi connection timed out."
      );

      return false;
    }

    Serial.print(".");
    delay(400);
  }

  Serial.println(
      "\nWi-Fi connected."
  );

  Serial.print(
      "IP address: "
  );

  Serial.println(
      WiFi.localIP()
  );

  return true;
}

// ============================================================
// HTTP HANDLERS
// ============================================================

esp_err_t rootHandler(
    httpd_req_t* req
) {
  httpd_resp_set_type(
      req,
      "text/html"
  );

  httpd_resp_set_hdr(
      req,
      "Cache-Control",
      "no-store"
  );

  return httpd_resp_send(
      req,
      DASHBOARD_HTML,
      HTTPD_RESP_USE_STRLEN
  );
}

esp_err_t statusHandler(
    httpd_req_t* req
) {
  float normal = 0;
  float violence = 0;
  float decodeResize = 0;
  float quantizeMs = 0;
  float inferenceMs = 0;

  int streak = 0;
  bool isViolence = false;

  uint32_t inferences = 0;
  uint32_t alerts = 0;

  if (
      xSemaphoreTake(
          stateMutex,
          pdMS_TO_TICKS(50)
      ) ==
      pdTRUE
  ) {
    normal =
        lastNormalScore;

    violence =
        lastViolenceScore;

    decodeResize =
        lastDecodeResizeMs;

    quantizeMs =
        lastQuantizeMs;

    inferenceMs =
        lastInferenceMs;

    streak =
        lastPublishedStreak;

    isViolence =
        lastPredictionViolence;

    inferences =
        inferenceCount;

    alerts =
        alertCount;

    xSemaphoreGive(
        stateMutex
    );
  }

  uint32_t eventId = 0;
  bool snapshotReady = false;

  if (
      xSemaphoreTake(
          alertJpegMutex,
          pdMS_TO_TICKS(20)
      ) ==
      pdTRUE
  ) {
    eventId =
        alertEventId;

    snapshotReady =
        alertSnapshotReady;

    xSemaphoreGive(
        alertJpegMutex
    );
  }

  char json[512];

  snprintf(
      json,
      sizeof(json),
      "{"
      "\"normal\":%.6f,"
      "\"violence\":%.6f,"
      "\"is_violence\":%s,"
      "\"streak\":%d,"
      "\"required\":%d,"
      "\"threshold\":%.3f,"
      "\"decode_resize_ms\":%.3f,"
      "\"quantize_ms\":%.3f,"
      "\"inference_ms\":%.3f,"
      "\"camera_fps\":%.3f,"
      "\"inferences\":%u,"
      "\"alerts\":%u,"
      "\"alert_event\":%u,"
      "\"snapshot_ready\":%s"
      "}",

      normal,
      violence,

      isViolence
          ? "true"
          : "false",

      streak,
      REQUIRED_CONSECUTIVE,
      VIOLENCE_THRESHOLD,

      decodeResize,
      quantizeMs,
      inferenceMs,

      captureFps,

      static_cast<unsigned int>(
          inferences
      ),

      static_cast<unsigned int>(
          alerts
      ),

      static_cast<unsigned int>(
          eventId
      ),

      snapshotReady
          ? "true"
          : "false"
  );

  httpd_resp_set_type(
      req,
      "application/json"
  );

  httpd_resp_set_hdr(
      req,
      "Cache-Control",
      "no-store"
  );

  httpd_resp_set_hdr(
      req,
      "Access-Control-Allow-Origin",
      "*"
  );

  return httpd_resp_sendstr(
      req,
      json
  );
}

esp_err_t snapshotHandler(
    httpd_req_t* req
) {
  size_t len = 0;
  uint8_t* copy = nullptr;

  if (
      xSemaphoreTake(
          alertJpegMutex,
          pdMS_TO_TICKS(200)
      ) !=
      pdTRUE
  ) {
    return httpd_resp_send_err(
        req,
        HTTPD_500_INTERNAL_SERVER_ERROR,
        "Snapshot mutex timeout"
    );
  }

  if (
      !alertSnapshotReady ||
      alertJpegLen == 0
  ) {
    xSemaphoreGive(
        alertJpegMutex
    );

    return httpd_resp_send_err(
        req,
        HTTPD_404_NOT_FOUND,
        "No alert snapshot available"
    );
  }

  len =
      alertJpegLen;

  copy =
      static_cast<uint8_t*>(
          heap_caps_malloc_prefer(
              len,
              2,
              MALLOC_CAP_SPIRAM |
                  MALLOC_CAP_8BIT,
              MALLOC_CAP_INTERNAL |
                  MALLOC_CAP_8BIT
          )
      );

  if (copy) {
    memcpy(
        copy,
        alertJpeg,
        len
    );
  }

  xSemaphoreGive(
      alertJpegMutex
  );

  if (!copy) {
    return httpd_resp_send_err(
        req,
        HTTPD_500_INTERNAL_SERVER_ERROR,
        "Snapshot copy allocation failed"
    );
  }

  httpd_resp_set_type(
      req,
      "image/jpeg"
  );

  httpd_resp_set_hdr(
      req,
      "Cache-Control",
      "no-store"
  );

  httpd_resp_set_hdr(
      req,
      "Access-Control-Allow-Origin",
      "*"
  );

  const esp_err_t result =
      httpd_resp_send(
          req,
          reinterpret_cast<const char*>(
              copy
          ),
          len
      );

  free(copy);

  return result;
}

// ============================================================
// SINGLE JPEG TEST ENDPOINT
// ============================================================

esp_err_t frameHandler(httpd_req_t* req) {
  size_t jpegLen = 0;

  uint8_t* copy =
      static_cast<uint8_t*>(
          heap_caps_malloc(
              MAX_JPEG_BYTES,
              MALLOC_CAP_SPIRAM |
              MALLOC_CAP_8BIT
          )
      );

  if (!copy) {
    return httpd_resp_send_err(
        req,
        HTTPD_500_INTERNAL_SERVER_ERROR,
        "Frame buffer allocation failed"
    );
  }

  if (
      xSemaphoreTake(
          latestJpegMutex,
          pdMS_TO_TICKS(200)
      ) == pdTRUE
  ) {
    if (
        latestJpegReady &&
        latestJpegLen > 0 &&
        latestJpegLen <= MAX_JPEG_BYTES
    ) {
      jpegLen = latestJpegLen;
      memcpy(copy, latestJpeg, jpegLen);
    }

    xSemaphoreGive(latestJpegMutex);
  }

  if (jpegLen == 0) {
    free(copy);

    return httpd_resp_send_err(
        req,
        HTTPD_503_SERVICE_UNAVAILABLE,
        "No camera frame available yet"
    );
  }

  httpd_resp_set_type(req, "image/jpeg");
  httpd_resp_set_hdr(req, "Cache-Control", "no-store");

  const esp_err_t result =
      httpd_resp_send(
          req,
          reinterpret_cast<const char*>(copy),
          jpegLen
      );

  free(copy);
  return result;
}

// ============================================================
// MJPEG STREAM
// ============================================================

esp_err_t streamHandler(
    httpd_req_t* req
) {
  esp_err_t result =
      httpd_resp_set_type(
          req,
          STREAM_CONTENT_TYPE
      );

  if (
      result !=
      ESP_OK
  ) {
    return result;
  }

  httpd_resp_set_hdr(
      req,
      "Access-Control-Allow-Origin",
      "*"
  );

  httpd_resp_set_hdr(
      req,
      "Cache-Control",
      "no-store"
  );

  uint8_t* streamCopy =
      static_cast<uint8_t*>(
          heap_caps_malloc(
              MAX_JPEG_BYTES,
              MALLOC_CAP_SPIRAM |
                  MALLOC_CAP_8BIT
          )
      );

  if (!streamCopy) {
    return ESP_ERR_NO_MEM;
  }

  uint32_t lastSequence = 0;

  Serial.println(
      "Stream client connected."
  );

  while (true) {
    size_t jpegLen = 0;
    uint32_t sequence = 0;

    if (
        xSemaphoreTake(
            latestJpegMutex,
            pdMS_TO_TICKS(100)
        ) ==
        pdTRUE
    ) {
      if (
          latestJpegReady &&
          latestJpegSequence !=
              lastSequence &&
          latestJpegLen > 0 &&
          latestJpegLen <=
              MAX_JPEG_BYTES
      ) {
        jpegLen =
            latestJpegLen;

        sequence =
            latestJpegSequence;

        memcpy(
            streamCopy,
            latestJpeg,
            jpegLen
        );
      }

      xSemaphoreGive(
          latestJpegMutex
      );
    }

    if (
        jpegLen == 0
    ) {
      vTaskDelay(
          pdMS_TO_TICKS(10)
      );

      continue;
    }

    result =
        httpd_resp_send_chunk(
            req,
            STREAM_BOUNDARY,
            strlen(
                STREAM_BOUNDARY
            )
        );

    if (
        result ==
        ESP_OK
    ) {
      char header[96];

      const size_t headerLen =
          snprintf(
              header,
              sizeof(header),
              STREAM_PART,
              static_cast<unsigned int>(
                  jpegLen
              )
          );

      result =
          httpd_resp_send_chunk(
              req,
              header,
              headerLen
          );
    }

    if (
        result ==
        ESP_OK
    ) {
      result =
          httpd_resp_send_chunk(
              req,
              reinterpret_cast<const char*>(
                  streamCopy
              ),
              jpegLen
          );
    }

    if (
        result !=
        ESP_OK
    ) {
      break;
    }

    lastSequence =
        sequence;
  }

  free(
      streamCopy
  );

  Serial.println(
      "Stream client disconnected."
  );

  return result;
}

// ============================================================
// START WEB SERVERS
// ============================================================

bool startWebServers() {
  httpd_config_t dashboardConfig =
      HTTPD_DEFAULT_CONFIG();

  dashboardConfig.server_port =
      80;

  dashboardConfig.max_uri_handlers =
      5;

  dashboardConfig.stack_size =
      8192;

  httpd_uri_t rootUri = {
      .uri = "/",
      .method = HTTP_GET,
      .handler = rootHandler,
      .user_ctx = nullptr
  };

  httpd_uri_t statusUri = {
      .uri = "/status",
      .method = HTTP_GET,
      .handler = statusHandler,
      .user_ctx = nullptr
  };

  httpd_uri_t snapshotUri = {
      .uri = "/snapshot",
      .method = HTTP_GET,
      .handler = snapshotHandler,
      .user_ctx = nullptr
  };

  httpd_uri_t frameUri = {
      .uri = "/frame.jpg",
      .method = HTTP_GET,
      .handler = frameHandler,
      .user_ctx = nullptr
  };

  if (
      httpd_start(
          &dashboardHttpd,
          &dashboardConfig
      ) !=
      ESP_OK
  ) {
    Serial.println(
        "Dashboard server failed."
    );

    return false;
  }

  httpd_register_uri_handler(
      dashboardHttpd,
      &rootUri
  );

  httpd_register_uri_handler(
      dashboardHttpd,
      &statusUri
  );

  httpd_register_uri_handler(
      dashboardHttpd,
      &snapshotUri
  );

  httpd_register_uri_handler(
      dashboardHttpd,
      &frameUri
  );

  httpd_config_t streamConfig =
      HTTPD_DEFAULT_CONFIG();

  streamConfig.server_port =
      81;

  streamConfig.ctrl_port =
      dashboardConfig.ctrl_port + 1;

  streamConfig.max_uri_handlers =
      2;

  streamConfig.max_open_sockets =
      4;

  streamConfig.recv_wait_timeout =
      5;

  streamConfig.send_wait_timeout =
      5;

  streamConfig.stack_size =
      8192;

  httpd_uri_t streamUri = {
      .uri = "/stream",
      .method = HTTP_GET,
      .handler = streamHandler,
      .user_ctx = nullptr
  };

  if (
      httpd_start(
          &streamHttpd,
          &streamConfig
      ) !=
      ESP_OK
  ) {
    Serial.println(
        "Stream server failed."
    );

    return false;
  }

  httpd_register_uri_handler(
      streamHttpd,
      &streamUri
  );

  Serial.println();
  Serial.println(
      "Web servers started."
  );

  Serial.print(
      "Dashboard: http://"
  );

  Serial.println(
      WiFi.localIP()
  );

  Serial.print(
      "Stream:    http://"
  );

  Serial.print(
      WiFi.localIP()
  );

  Serial.println(
      ":81/stream"
  );

  return true;
}

// ============================================================
// SETUP
// ============================================================

void setup() {
  Serial.begin(
      115200
  );

  delay(
      2000
  );

  Serial.println();
  Serial.println(
      "ESP32-S3 V4 EDGE AI VIOLENCE DETECTOR"
  );

  Serial.println(
      "======================================"
  );

  if (
      psramFound()
  ) {
    Serial.println(
        "PSRAM detected."
    );
  } else {
    haltForever(
        "PSRAM NOT DETECTED."
    );
  }

  printMemory(
      "BOOT"
  );

  if (
      !initModel()
  ) {
    haltForever(
        "MODEL INITIALIZATION FAILED."
    );
  }

  if (
      !initBuffers()
  ) {
    haltForever(
        "BUFFER INITIALIZATION FAILED."
    );
  }

  if (
      !initCamera()
  ) {
    haltForever(
        "CAMERA INITIALIZATION FAILED."
    );
  }

  printMemory(
      "AFTER MODEL + CAMERA"
  );

  /*
    Keep Wi-Fi / HTTP free from the continuous camera loop.
    cameraTask and aiTask both run on Core 1.
  */

  BaseType_t cameraTaskResult =
      xTaskCreatePinnedToCore(
          cameraTask,
          "cameraTask",
          8192,
          nullptr,
          3,
          nullptr,
          1
      );

  BaseType_t aiTaskResult =
      xTaskCreatePinnedToCore(
          aiTask,
          "aiTask",
          16384,
          nullptr,
          1,
          nullptr,
          1
      );

  if (
      cameraTaskResult != pdPASS ||
      aiTaskResult != pdPASS
  ) {
    haltForever(
        "FAILED TO CREATE CAMERA/AI TASK."
    );
  }

  Serial.println();
  Serial.println(
      "Camera and AI tasks started."
  );

  Serial.print(
      "Waiting for first camera frame"
  );

  const unsigned long frameWaitStart =
      millis();

  while (
      !latestJpegReady &&
      millis() - frameWaitStart < 5000
  ) {
    Serial.print(".");
    delay(100);
  }

  Serial.println();

  if (latestJpegReady) {
    Serial.printf(
        "First JPEG ready: %u bytes\n",
        static_cast<unsigned int>(
            latestJpegLen
        )
    );
  } else {
    Serial.println(
        "WARNING: no JPEG arrived within 5 seconds."
    );
  }

  if (
      connectWiFi()
  ) {
    if (!startWebServers()) {
      Serial.println(
          "WARNING: web server did not start."
      );
    }
  } else {
    Serial.println(
        "Wi-Fi unavailable. "
        "AI will still run locally."
    );
  }

  Serial.println(
      "V4 input: 1 x 96 x 96 x 10"
  );

  Serial.println(
      "AI sampling: 440 ms"
  );

  Serial.println(
      "Temporal span: ~3.96 s"
  );
}

// ============================================================
// LOOP
// ============================================================

void loop() {
  // All continuous work is handled by FreeRTOS tasks
  // and the HTTP server.
  delay(
      1000
  );
}
