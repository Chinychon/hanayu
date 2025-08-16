import sounddevice as sd
import logging
from logging_config import *  # noqa: F403

try:
    device_info = sd.query_devices(kind='output')
    if device_info and 'samplerates' in device_info:
            logging.info("Supported sample rates for the default output device:")
        # The samplerates are given as a range
            logging.info(f"  Min: {device_info['samplerates'][0]}")
            logging.info(f"  Max: {device_info['samplerates'][1]}")
    elif device_info:
            logging.info("Could not determine specific supported sample rates, but device found:")
            logging.info(device_info)
    else:
            logging.error("No output audio devices found.")
except Exception as e:
        logging.error(f"An error occurred: {e}")
