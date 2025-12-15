"""
Chrome Dinosaur Game Interface.

This module provides the interface to interact with Chrome's Dinosaur Game
using Selenium WebDriver for browser automation.
"""

from selenium import webdriver
from selenium.webdriver.chrome.service import Service
from webdriver_manager.chrome import ChromeDriverManager
from skimage import transform, color, exposure, io
import skimage
from selenium.webdriver.common.by import By
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.keys import Keys
from selenium.webdriver.common.action_chains import ActionChains
from selenium.common.exceptions import (
    WebDriverException,
    NoSuchElementException,
    JavascriptException,
    TimeoutException
)
from io import BytesIO
from PIL import Image
import base64
import numpy as np
import cv2
import logging
from time import sleep

import config


class GameError(Exception):
    """Custom exception for game-related errors."""
    pass


class game:
    """
    Class to open the Chrome Dino Game and interact with it.

    Provides methods for:
    - Game control (jump, restart)
    - State observation (screenshot, score, crash detection)
    - Browser management (initialization, cleanup)
    """

    def __init__(self, headless=False):
        """
        Initialize the webdriver, navigate to game page and set game parameters.

        Args:
            headless: Run browser in headless mode (no GUI)

        Raises:
            GameError: If browser initialization fails
        """
        self.logger = logging.getLogger('DinoAI.Game')
        self.driver = None
        self.action_chains = None

        try:
            chrome_options = Options()
            chrome_options.add_argument("disable-infobars")
            chrome_options.add_argument("--mute-audio")
            chrome_options.add_argument("--disable-gpu")
            chrome_options.add_argument("--no-sandbox")
            chrome_options.add_argument("--disable-dev-shm-usage")

            if headless:
                chrome_options.add_argument("--headless")
                self.logger.info("Running in headless mode")

            self.logger.info("Initializing Chrome WebDriver...")
            self.driver = webdriver.Chrome(
                ChromeDriverManager().install(),
                options=chrome_options
            )
            self.driver.set_window_size(config.WINDOW_WIDTH, config.WINDOW_HEIGHT)
            self.driver.get(config.GAME_URL)

            self.action_chains = ActionChains(self.driver)

            # Wait for game to load and set speed
            sleep(1)
            self._execute_script(f"Runner.instance_.setSpeed({config.GAME_SPEED})")

            self.leading_len = len("data:image/png;base64,")
            self.logger.info("Game initialized successfully")

        except WebDriverException as e:
            self.logger.error(f"Failed to initialize WebDriver: {str(e)}")
            self.close()
            raise GameError(f"Failed to initialize game browser: {str(e)}")
        except Exception as e:
            self.logger.error(f"Unexpected error during initialization: {str(e)}")
            self.close()
            raise GameError(f"Failed to initialize game: {str(e)}")

    def _execute_script(self, script, default=None):
        """
        Execute JavaScript in browser with error handling.

        Args:
            script: JavaScript code to execute
            default: Default value to return on error

        Returns:
            Result of script execution or default value
        """
        try:
            return self.driver.execute_script(script)
        except JavascriptException as e:
            self.logger.warning(f"JavaScript error: {str(e)}")
            return default
        except WebDriverException as e:
            self.logger.warning(f"WebDriver error executing script: {str(e)}")
            return default

    def up(self):
        """
        Make the dinosaur jump by sending an arrow up key event.

        Raises:
            GameError: If action fails
        """
        try:
            self.action_chains.key_down(Keys.ARROW_UP).perform()
        except WebDriverException as e:
            self.logger.warning(f"Failed to perform jump action: {str(e)}")

    def isCrashed(self):
        """
        Check if the dinosaur has crashed into an obstacle.

        Returns:
            bool: True if crashed, False otherwise
        """
        result = self._execute_script("return Runner.instance_.crashed", False)
        return bool(result)

    def getScore(self):
        """
        Get the current score of the game.

        Returns:
            int: Current score (0 if unable to get score)
        """
        try:
            digits = self._execute_script(
                "return Runner.instance_.distanceMeter.digits",
                ['0']
            )
            if digits:
                return int(''.join(str(d) for d in digits))
            return 0
        except (ValueError, TypeError) as e:
            self.logger.warning(f"Failed to parse score: {str(e)}")
            return 0

    def restart(self):
        """
        Restart the game by executing the restart function.
        """
        try:
            self._execute_script('Runner.instance_.restart()')
            sleep(0.2)
        except Exception as e:
            self.logger.warning(f"Failed to restart game: {str(e)}")

    def getScreen(self):
        """
        Take a screenshot and process it for neural network input.

        The processing pipeline:
        1. Capture canvas as base64 image
        2. Crop to relevant game area
        3. Convert to grayscale
        4. Resize to target dimensions
        5. Apply edge detection
        6. Normalize to [0, 1]

        Returns:
            np.array: Processed screenshot (60x120 float array)

        Raises:
            GameError: If screenshot capture fails
        """
        try:
            # Get canvas screenshot
            canvas = 'document.querySelector("#runner > div > canvas")'
            frame_img = self._execute_script(f'return {canvas}.toDataURL()')

            if not frame_img:
                raise GameError("Failed to capture canvas screenshot")

            # Decode base64 image
            frame_img = frame_img[self.leading_len:]
            frame_img = np.array(Image.open(BytesIO(base64.b64decode(frame_img))))[:, :, :3]

            # Crop to relevant area
            frame_img = frame_img[:config.CROP_HEIGHT, :config.CROP_WIDTH]

            # Convert to grayscale
            frame_img = cv2.cvtColor(frame_img, cv2.COLOR_BGR2GRAY)

            # Resize
            frame_img = np.array(Image.fromarray(frame_img).resize(
                (config.STATE_WIDTH, config.STATE_HEIGHT)
            ))

            # Rescale intensity
            frame_img = skimage.exposure.rescale_intensity(frame_img, out_range=(0, 255))

            # Apply edge detection
            im = np.uint8(frame_img)
            im = cv2.Canny(im, threshold1=config.CANNY_THRESHOLD_1, threshold2=config.CANNY_THRESHOLD_2)

            # Normalize
            frame_img = im / 255.0

            return frame_img

        except Exception as e:
            self.logger.error(f"Failed to capture/process screenshot: {str(e)}")
            # Return blank frame on error
            return np.zeros((config.STATE_HEIGHT, config.STATE_WIDTH))

    def close(self):
        """
        Close the webdriver and clean up resources.
        """
        if self.driver:
            try:
                self.driver.quit()
                self.logger.info("Browser closed successfully")
            except Exception as e:
                self.logger.warning(f"Error closing browser: {str(e)}")
            finally:
                self.driver = None

    def __del__(self):
        """Destructor to ensure browser is closed."""
        self.close()

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()
        return False
