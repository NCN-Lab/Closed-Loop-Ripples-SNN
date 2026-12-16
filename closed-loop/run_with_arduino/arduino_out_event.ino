/*
  * Arduino code to generate an output pulse on pin 13 when a command is received via serial.
  * The pulse width can be set by sending a command starting with 'W' followed by the desired width in microseconds.
  * To trigger the pulse, send the command 't'.
*/

const int OUT_PIN = 13;
unsigned long pulseWidth = 100000; // Default pulse width in microseconds
bool pulseActive = false;
unsigned long pulseStart = 0;

void setup() {
  pinMode(OUT_PIN, OUTPUT);
  digitalWrite(OUT_PIN, LOW);
  Serial.begin(115200);
}

String buffer = "";

void loop() {
  while (Serial.available()) {
    char c = Serial.read(); // Read one character at a time
    if (c == '\n') {
      processCommand(buffer); // Process the complete command (before next line)
      buffer = "";
    } else {
      buffer += c;
    }
  }

  unsigned long current_time = micros();
  if (pulseActive && (current_time - pulseStart >= pulseWidth)) {
      digitalWrite(OUT_PIN, LOW);
      pulseActive = false;
      }
// CPU is idle here unless serial arrives
}

void processCommand(String cmd) {
  if (cmd.startsWith("W")) {
    pulseWidth = cmd.substring(1).toInt();
  }
  else if (cmd == "t") {
    digitalWrite(OUT_PIN, HIGH);
    pulseStart = micros(); //micros if using microseconds, millis if using milliseconds
    pulseActive = true;
  }
}