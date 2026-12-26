// Integrated controller for TomatoAI: TB6560 rail rig + DHT11/YL-69 + HC-06
#include <DHT.h>

// TB6560 rail pins (matches rail_stepper_tb6560.ino)
const int PIN_STEP = 2;
const int PIN_DIR  = 3;
const int PIN_ENA  = 4;
const int PIN_LIMIT_MIN = 5;
const int PIN_LIMIT_MAX = 6;

// Sensors & status
#define DHTPIN 7
#define DHTTYPE DHT11
const int PIN_SOIL_AO = A0;
const int PIN_LED = 13;

const int SOIL_DRY_RAW = 850;
const int SOIL_WET_RAW = 320;

const unsigned int STEP_PULSE_US = 400;
const long STEPS_PER_STATION = 1600;
const unsigned long TELEMETRY_INTERVAL_MS = 2000;

DHT dht(DHTPIN, DHTTYPE);
HardwareSerial& btSerial = Serial1;

int currentStation = 0;
unsigned long lastTelemetryMs = 0;

void enableDriver(bool enabled) {
  digitalWrite(PIN_ENA, enabled ? LOW : HIGH);
}

void stepMotor(bool forward, long steps) {
  digitalWrite(PIN_DIR, forward ? HIGH : LOW);
  for (long i = 0; i < steps; i++) {
    if (forward && digitalRead(PIN_LIMIT_MAX) == LOW) {
      publishStatus("LIMIT_MAX");
      break;
    }
    if (!forward && digitalRead(PIN_LIMIT_MIN) == LOW) {
      currentStation = 0;
      publishStatus("LIMIT_MIN");
      break;
    }
    digitalWrite(PIN_STEP, HIGH);
    delayMicroseconds(STEP_PULSE_US);
    digitalWrite(PIN_STEP, LOW);
    delayMicroseconds(STEP_PULSE_US);
  }
}

void homeRail() {
  publishStatus("HOMING");
  unsigned long startMs = millis();
  while (digitalRead(PIN_LIMIT_MIN) == HIGH) {
    stepMotor(false, 20);
    if (millis() - startMs > 30000) {
      publishStatus("HOME_TIMEOUT");
      return;
    }
  }
  currentStation = 0;
  publishStatus("HOME_OK");
}

void publishStatus(const char* msg) {
  Serial.print("STATUS,");
  Serial.println(msg);
  btSerial.print("STATUS,");
  btSerial.println(msg);
}

void publishTelemetry() {
  float h = dht.readHumidity();
  float t = dht.readTemperature();
  int raw = analogRead(PIN_SOIL_AO);
  long pct = map(raw, SOIL_DRY_RAW, SOIL_WET_RAW, 0, 100);
  if (pct < 0) pct = 0;
  if (pct > 100) pct = 100;

  if (isnan(h) || isnan(t)) {
    publishStatus("DHT_ERR");
    return;
  }

  char line[128];
  snprintf(
      line,
      sizeof(line),
      "DATA,%d,%.1f,%.1f,%ld,%d",
      currentStation,
      t,
      h,
      pct,
      raw
  );
  Serial.println(line);
  btSerial.println(line);
}

void handleCommand(char cmd) {
  if (cmd == 'N') {
    stepMotor(true, STEPS_PER_STATION);
    currentStation++;
    publishStatus("STATION_OK");
    publishTelemetry();
  } else if (cmd == 'H') {
    homeRail();
  } else if (cmd == 'S') {
    publishTelemetry();
  }
}

void setup() {
  Serial.begin(9600);
  btSerial.begin(9600);
  dht.begin();

  pinMode(PIN_STEP, OUTPUT);
  pinMode(PIN_DIR, OUTPUT);
  pinMode(PIN_ENA, OUTPUT);
  pinMode(PIN_LIMIT_MIN, INPUT_PULLUP);
  pinMode(PIN_LIMIT_MAX, INPUT_PULLUP);
  pinMode(PIN_LED, OUTPUT);

  enableDriver(true);
  homeRail();
  publishStatus("SYSTEM_READY");
}

void loop() {
  if (Serial.available() > 0) {
    handleCommand(Serial.read());
  }
  if (btSerial.available() > 0) {
    handleCommand(btSerial.read());
  }

  unsigned long now = millis();
  if (now - lastTelemetryMs >= TELEMETRY_INTERVAL_MS) {
    lastTelemetryMs = now;
    publishTelemetry();
  }
}
