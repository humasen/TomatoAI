// Hybrid environmental sensing & HC-06 Bluetooth telemetry for TomatoAI (Mega)
#include <DHT.h>

#define DHTPIN 7
#define DHTTYPE DHT11

const int PIN_SOIL_AO = A0;
const int PIN_SOIL_DO = 8;
const int PIN_LED = 13;

const int SOIL_DRY_RAW = 850;
const int SOIL_WET_RAW = 320;

DHT dht(DHTPIN, DHTTYPE);
HardwareSerial& btSerial = Serial1; // D18 (TX1), D19 (RX1)

int readSoilMoisturePercent() {
  int raw = analogRead(PIN_SOIL_AO);
  long pct = map(raw, SOIL_DRY_RAW, SOIL_WET_RAW, 0, 100);
  if (pct < 0) pct = 0;
  if (pct > 100) pct = 100;
  return (int)pct;
}

void setup() {
  Serial.begin(9600);
  btSerial.begin(9600);
  dht.begin();

  pinMode(PIN_SOIL_DO, INPUT);
  pinMode(PIN_LED, OUTPUT);
  digitalWrite(PIN_LED, LOW);

  Serial.println("SENSORS_READY");
}

void loop() {
  float humidity = dht.readHumidity();
  float tempC = dht.readTemperature();
  int soilRaw = analogRead(PIN_SOIL_AO);
  int soilPct = readSoilMoisturePercent();
  int soilAlert = (digitalRead(PIN_SOIL_DO) == LOW) ? 1 : 0;

  if (isnan(humidity) || isnan(tempC)) {
    Serial.println("ERR,DHT11_READ");
    delay(2000);
    return;
  }

  char payload[96];
  snprintf(
      payload,
      sizeof(payload),
      "%.1f,%.1f,%d,%d,%d",
      tempC,
      humidity,
      soilPct,
      soilRaw,
      soilAlert
  );

  Serial.println(payload);
  btSerial.println(payload);

  digitalWrite(PIN_LED, HIGH);
  delay(200);
  digitalWrite(PIN_LED, LOW);
  delay(1800);
}
