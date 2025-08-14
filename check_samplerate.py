import sounddevice as sd

try:
    device_info = sd.query_devices(kind='output')
    if device_info and 'samplerates' in device_info:
        print("Supported sample rates for the default output device:")
        # The samplerates are given as a range
        print(f"  Min: {device_info['samplerates'][0]}")
        print(f"  Max: {device_info['samplerates'][1]}")
    elif device_info:
        print("Could not determine specific supported sample rates, but device found:")
        print(device_info)
    else:
        print("No output audio devices found.")
except Exception as e:
    print(f"An error occurred: {e}")
