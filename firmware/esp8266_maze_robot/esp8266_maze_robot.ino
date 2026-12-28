/*
 * Maze Robot — ESP8266 NodeMCU (CP2102) + L293D Motor Shield Firmware
 *
 * Compatible 1:1 with `maze_robot.hardware.transports.HttpWifiTransport`:
 *   - POST /cmd    JSON: {"cmd":"FORWARD|LEFT|RIGHT|STOP","speed":0.45,"duration_ms":250,"seq":1}
 *   - POST /stop   Emergency STOP (idempotent, works with or without JSON body)
 *   - GET  /health Health + IP + Wi-Fi RSSI check
 *   - GET  /state  Current motor state, last seq, watchdog status
 *
 * Safety guarantees implemented on MCU:
 *   1. Motors ALWAYS start stopped on boot.
 *   2. Every motion pulse is hard-capped at MAX_PULSE_MS and auto-stops when expired.
 *   3. If Wi-Fi drops during motion, motors stop immediately.
 *   4. No external JSON library required (built-in ESP8266WiFi + ESP8266WebServer only).
 *
 * Pinout for standard NodeMCU L293D Motor Shield:
 *   - Motor A: PWMA = D1 (GPIO5), DA = D3 (GPIO0)
 *   - Motor B: PWMB = D2 (GPIO4), DB = D4 (GPIO2, onboard LED)
 */

#include <ESP8266WiFi.h>
#include <ESP8266WebServer.h>
#include <ESP8266mDNS.h>

#if __has_include("secrets.h")
  #include "secrets.h"
#else
  #error "Create firmware/esp8266_maze_robot/secrets.h from secrets.example.h before compiling."
#endif

// ---- NodeMCU L293D Motor Shield Pins ----
constexpr uint8_t PIN_PWMA = D1; // GPIO5
constexpr uint8_t PIN_PWMB = D2; // GPIO4
constexpr uint8_t PIN_DA   = D3; // GPIO0
constexpr uint8_t PIN_DB   = D4; // GPIO2

// ---- Quick Motor Calibration Flags (flip if wheels spin backward / swapped) ----
constexpr bool SWAP_LEFT_RIGHT = false; // Front = curved NodeMCU end, Rear = caster wheel
constexpr bool INVERT_LEFT     = false; // true if Left wheel spins backward on FORWARD
constexpr bool INVERT_RIGHT    = true;  // Motor B mounted mirrored on 2WD chassis (verified via video)

constexpr float LEFT_PWM_SCALE = 1.0f;
constexpr float RIGHT_PWM_SCALE = 1.0f;
constexpr char MDNS_HOSTNAME[] = "mazerobot";
static_assert(LEFT_PWM_SCALE > 0.0f && RIGHT_PWM_SCALE > 0.0f, "PWM scales must be positive");

// ---- PWM & Safety Watchdog Limits ----
constexpr int PWM_RANGE      = 1023;
constexpr int PWM_MIN_MOVE   = 380;   // overcome L293D voltage drop + yellow TT gearbox friction (slowed ~half excess torque)
constexpr int PWM_MAX_SAFE   = 620;   // cap peak speed (~half speed) for responsive visual closed-loop control
constexpr unsigned long MAX_PULSE_MS = 1000; // hard MCU cap regardless of PC request
constexpr uint16_t HTTP_PORT = 80;

ESP8266WebServer server(HTTP_PORT);

// ---- Runtime State ----
String activeCmd = "STOP";
int lastSeq = 0;
float lastSpeed = 0.0f;
unsigned long pulseEndMs = 0;
bool motionActive = false;
unsigned long totalCommands = 0;

void setWheel(uint8_t pwmPin, uint8_t dirPin, int dirSign, int pwmValue, bool invert) {
  if (dirSign == 0 || pwmValue <= 0) {
    analogWrite(pwmPin, 0);
    return;
  }
  bool forwardHigh = (dirSign > 0);
  if (invert) {
    forwardHigh = !forwardHigh;
  }
  digitalWrite(dirPin, forwardHigh ? HIGH : LOW);
  analogWrite(pwmPin, constrain(pwmValue, 0, PWM_MAX_SAFE));
}

void setDifferentialDrive(int leftSign, int rightSign, float speedRatio) {
  if (leftSign == 0 && rightSign == 0) {
    analogWrite(PIN_PWMA, 0);
    analogWrite(PIN_PWMB, 0);
    return;
  }
  float clamped = constrain(speedRatio, 0.0f, 1.0f);
  int pwm = 0;
  if (clamped > 0.01f) {
    pwm = PWM_MIN_MOVE + (int)((PWM_MAX_SAFE - PWM_MIN_MOVE) * clamped);
  }
  int leftPwm = (int)constrain(pwm * LEFT_PWM_SCALE, 0.0f, (float)PWM_MAX_SAFE);
  int rightPwm = (int)constrain(pwm * RIGHT_PWM_SCALE, 0.0f, (float)PWM_MAX_SAFE);
  if (!SWAP_LEFT_RIGHT) {
    setWheel(PIN_PWMA, PIN_DA, leftSign, leftPwm, INVERT_LEFT);
    setWheel(PIN_PWMB, PIN_DB, rightSign, rightPwm, INVERT_RIGHT);
  } else {
    setWheel(PIN_PWMB, PIN_DB, leftSign, leftPwm, INVERT_LEFT);
    setWheel(PIN_PWMA, PIN_DA, rightSign, rightPwm, INVERT_RIGHT);
  }
}

void stopMotors(const char* reason = nullptr) {
  analogWrite(PIN_PWMA, 0);
  analogWrite(PIN_PWMB, 0);
  activeCmd = "STOP";
  lastSpeed = 0.0f;
  motionActive = false;
  pulseEndMs = 0;
  if (reason != nullptr) {
    Serial.print(F("[STOP] "));
    Serial.println(reason);
  }
}

// ---- Minimal JSON field extractors (zero external dependencies) ----
bool extractJsonString(const String& body, const char* key, String& out) {
  String pattern = String("\"") + key + "\"";
  int k = body.indexOf(pattern);
  if (k < 0) return false;
  int colon = body.indexOf(':', k + pattern.length());
  if (colon < 0) return false;
  int q1 = body.indexOf('"', colon + 1);
  if (q1 < 0) return false;
  int q2 = body.indexOf('"', q1 + 1);
  if (q2 < 0) return false;
  out = body.substring(q1 + 1, q2);
  out.trim();
  return true;
}

bool extractJsonNumber(const String& body, const char* key, float& out) {
  String pattern = String("\"") + key + "\"";
  int k = body.indexOf(pattern);
  if (k < 0) return false;
  int colon = body.indexOf(':', k + pattern.length());
  if (colon < 0) return false;
  int start = colon + 1;
  while (start < (int)body.length() && (body[start] == ' ' || body[start] == '\t')) {
    start++;
  }
  int end = start;
  while (end < (int)body.length()) {
    char c = body[end];
    if ((c >= '0' && c <= '9') || c == '.' || c == '-' || c == '+') {
      end++;
    } else {
      break;
    }
  }
  if (end <= start) return false;
  out = body.substring(start, end).toFloat();
  return true;
}

String buildStateJson() {
  unsigned long remMs = 0;
  if (motionActive) {
    long diff = (long)(pulseEndMs - millis());
    remMs = diff > 0 ? (unsigned long)diff : 0;
  }
  String json = "{";
  json += "\"ok\":true,";
  json += "\"hostname\":\"mazerobot.local\",";
  json += "\"cmd\":\"" + activeCmd + "\",";
  json += "\"seq\":" + String(lastSeq) + ",";
  json += "\"speed\":" + String(lastSpeed, 3) + ",";
  json += "\"remaining_ms\":" + String(remMs) + ",";
  json += "\"total_commands\":" + String(totalCommands) + ",";
  json += "\"ip\":\"" + WiFi.localIP().toString() + "\",";
  json += "\"rssi\":" + String(WiFi.RSSI());
  json += "}";
  return json;
}

bool applyCommand(const String& rawCmd, float speed, unsigned long durationMs, int seq) {
  String cmd = rawCmd;
  cmd.toUpperCase();
  lastSeq = seq;
  totalCommands++;

  if (cmd == "STOP" || cmd == "S" || durationMs == 0 || speed <= 0.0f) {
    stopMotors("cmd_stop");
    return true;
  }

  unsigned long safeDuration = min(durationMs, MAX_PULSE_MS);
  float safeSpeed = constrain(speed, 0.0f, 1.0f);

  if (cmd == "FORWARD" || cmd == "F") {
    setDifferentialDrive(+1, +1, safeSpeed);
    activeCmd = "FORWARD";
  } else if (cmd == "BACKWARD" || cmd == "B") {
    setDifferentialDrive(-1, -1, safeSpeed);
    activeCmd = "BACKWARD";
  } else if (cmd == "LEFT" || cmd == "L") {
    setDifferentialDrive(-1, +1, safeSpeed);
    activeCmd = "LEFT";
  } else if (cmd == "RIGHT" || cmd == "R") {
    setDifferentialDrive(+1, -1, safeSpeed);
    activeCmd = "RIGHT";
  } else {
    stopMotors("invalid_cmd");
    return false;
  }

  lastSpeed = safeSpeed;
  pulseEndMs = millis() + safeDuration;
  motionActive = true;
  Serial.printf("[CMD] seq=%d cmd=%s speed=%.2f dur=%lu ms\n",
                seq, activeCmd.c_str(), safeSpeed, safeDuration);
  return true;
}

// ---- HTTP Handlers ----
void handleHealth() {
  server.send(200, "application/json", buildStateJson());
}

void handleState() {
  server.send(200, "application/json", buildStateJson());
}

void handleStop() {
  stopMotors("http_stop");
  server.send(200, "application/json", buildStateJson());
}

void handleCmd() {
  String body = server.arg("plain");
  String cmd = "";
  if (!extractJsonString(body, "cmd", cmd)) {
    stopMotors("missing_cmd");
    server.send(400, "application/json", "{\"ok\":false,\"error\":\"missing_cmd\"}");
    return;
  }
  float speed = 0.45f;
  float durF = 220.0f;
  float seqF = (float)(lastSeq + 1);
  extractJsonNumber(body, "speed", speed);
  extractJsonNumber(body, "duration_ms", durF);
  extractJsonNumber(body, "seq", seqF);

  if (durF < 0.0f || speed < 0.0f || speed > 1.0f) {
    stopMotors("invalid_bounds");
    server.send(400, "application/json", "{\"ok\":false,\"error\":\"invalid_bounds\"}");
    return;
  }

  bool ok = applyCommand(cmd, speed, (unsigned long)durF, (int)seqF);
  if (!ok) {
    server.send(400, "application/json", "{\"ok\":false,\"error\":\"unsupported_cmd\"}");
    return;
  }
  server.send(200, "application/json", buildStateJson());
}

// ---- Optional USB Serial bench test (F/L/R/S/I) ----
void pollSerialBenchTest() {
  if (!Serial.available()) return;
  char c = (char)Serial.read();
  if (c == 'F' || c == 'f') applyCommand("FORWARD", 0.45f, 250, lastSeq + 1);
  else if (c == 'B' || c == 'b') applyCommand("BACKWARD", 0.45f, 250, lastSeq + 1);
  else if (c == 'L' || c == 'l') applyCommand("LEFT", 0.45f, 220, lastSeq + 1);
  else if (c == 'R' || c == 'r') applyCommand("RIGHT", 0.45f, 220, lastSeq + 1);
  else if (c == 'S' || c == 's' || c == ' ') stopMotors("serial_stop");
  else if (c == 'I' || c == 'i') Serial.println(buildStateJson());
}

void setup() {
  // Cut motor power BEFORE anything else on boot.
  pinMode(PIN_PWMA, OUTPUT);
  pinMode(PIN_PWMB, OUTPUT);
  pinMode(PIN_DA, OUTPUT);
  pinMode(PIN_DB, OUTPUT);
  analogWriteRange(PWM_RANGE);
  analogWriteFreq(1000);
  stopMotors();

  Serial.begin(115200);
  delay(200);
  Serial.println();
  Serial.println(F("=== Maze Robot ESP8266 + L293D Firmware ==="));

  WiFi.mode(WIFI_STA);
  WiFi.setSleepMode(WIFI_NONE_SLEEP); // keep low HTTP latency for closed-loop control
  WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
  Serial.print(F("Connecting Wi-Fi: "));
  Serial.println(WIFI_SSID);

  unsigned long startAttempt = millis();
  while (WiFi.status() != WL_CONNECTED) {
    delay(250);
    Serial.print('.');
    if (millis() - startAttempt > 20000) {
      Serial.println(F("\n[WARN] Wi-Fi timeout, retrying..."));
      WiFi.disconnect();
      WiFi.begin(WIFI_SSID, WIFI_PASSWORD);
      startAttempt = millis();
    }
  }

  Serial.println();
  Serial.print(F("[READY] Robot IP: http://"));
  Serial.println(WiFi.localIP());
  Serial.println(F("Serial quick test: send F / L / R / S / I"));

  server.on("/health", HTTP_GET, handleHealth);
  server.on("/state", HTTP_GET, handleState);
  server.on("/cmd", HTTP_POST, handleCmd);
  server.on("/stop", HTTP_POST, handleStop);
  server.onNotFound([]() {
    server.send(404, "application/json", "{\"ok\":false,\"error\":\"not_found\"}");
  });
  if (MDNS.begin(MDNS_HOSTNAME)) {
    MDNS.addService("http", "tcp", HTTP_PORT);
  } else {
    Serial.println(F("[WARN] mDNS unavailable; use the robot IP."));
  }
  server.begin();
}

void loop() {
  // Independent MCU pulse expiration watchdog (overflow-safe unsigned comparison).
  if (motionActive && (long)(millis() - pulseEndMs) >= 0) {
    stopMotors("pulse_complete");
  }

  // Fail-safe: stop immediately if Wi-Fi drops while moving.
  if (motionActive && WiFi.status() != WL_CONNECTED) {
    stopMotors("wifi_lost");
  }

  server.handleClient();
  MDNS.update();
  pollSerialBenchTest();
}
