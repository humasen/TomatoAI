// TB6560 rail-mounted camera actuator control for TomatoAI

const int PIN_STEP = 2;
const int PIN_DIR  = 3;
const int PIN_ENA  = 4;
const int PIN_LIMIT_MIN = 5;
const int PIN_LIMIT_MAX = 6;

const unsigned int STEP_PULSE_US = 400;
const long TOTAL_STATIONS = 6;
const long STEPS_PER_STATION = 1600;

void enableDriver(bool enabled) {
  digitalWrite(PIN_ENA, enabled ? LOW : HIGH);
}

void stepMotor(bool forward, long steps) {
  digitalWrite(PIN_DIR, forward ? HIGH : LOW);
  for (long i = 0; i < steps; i++) {
    if (forward && digitalRead(PIN_LIMIT_MAX) == LOW) break;
    if (!forward && digitalRead(PIN_LIMIT_MIN) == LOW) break;
    digitalWrite(PIN_STEP, HIGH);
    delayMicroseconds(STEP_PULSE_US);
    digitalWrite(PIN_STEP, LOW);
    delayMicroseconds(STEP_PULSE_US);
  }
}

void homeRail() {
  while (digitalRead(PIN_LIMIT_MIN) == HIGH) {
    stepMotor(false, 20);
  }
}

void setup() {
  Serial.begin(9600);
  pinMode(PIN_STEP, OUTPUT);
  pinMode(PIN_DIR, OUTPUT);
  pinMode(PIN_ENA, OUTPUT);
  pinMode(PIN_LIMIT_MIN, INPUT_PULLUP);
  pinMode(PIN_LIMIT_MAX, INPUT_PULLUP);

  enableDriver(true);
  homeRail();
  Serial.println("RAIL_READY");
}

void loop() {
  if (Serial.available() > 0) {
    char cmd = Serial.read();
    if (cmd == 'N') {
      stepMotor(true, STEPS_PER_STATION);
      Serial.println("STATION_OK");
    } else if (cmd == 'H') {
      homeRail();
      Serial.println("HOME_OK");
    }
  }
}
