# `mr-smores-ventuno-backend`

Minimal Arduino App Lab backend app for VENTUNO Q running `arduino:llm` (`llamacpp:gemma-4-E4B_q4_0-it`) with no custom bricks.

## Install & Start on VENTUNO Q

```bash
rm -rf ~/ArduinoApps/mr-smores-ventuno-backend
cp -r ~/so101-ventuno-q/arduinoBrick/mr-smores-ventuno-backend ~/ArduinoApps/mr-smores-ventuno-backend
arduino-app-cli app start ~/ArduinoApps/mr-smores-ventuno-backend
arduino-app-cli app logs ~/ArduinoApps/mr-smores-ventuno-backend
```

> **Note:** Both this App Lab backend and `so101-ventuno-q/docker-compose.yml`'s standalone `llamacpp-models-runner` bind port `9999` and share the Hexagon NPU / 12 GB memory budget, so stop one before starting the other.

## Endpoints

| Client | URL |
|---|---|
| Host process on VENTUNO Q | `http://127.0.0.1:9999/v1/chat/completions` |
| Other Docker container on `mr-smores-ventuno-backend_default` (`external: true` or `--network mr-smores-ventuno-backend_default`) | `http://llamacpp-models-runner:9999/v1/chat/completions` |
| Other Docker container using `network_mode: host` | `http://127.0.0.1:9999/v1/chat/completions` |
