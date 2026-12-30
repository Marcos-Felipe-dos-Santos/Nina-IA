"""Lista os microfones disponíveis para usar em stt.device_index."""

import sounddevice as sd

if __name__ == "__main__":
    print("Dispositivos de entrada disponíveis:")
    for indice, dispositivo in enumerate(sd.query_devices()):
        if dispositivo["max_input_channels"] > 0:
            print(f"  [{indice}] {dispositivo['name']}")
