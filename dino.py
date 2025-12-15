"""
Dinosaur Sprite Controller.

This module provides a wrapper class for controlling the dinosaur sprite
in Chrome's Dinosaur Game.
"""

from time import sleep
import logging


class dino:
    """
    Class to interact with the Chrome Dino (Sprite).

    Provides a high-level interface for dinosaur actions like jumping
    and checking crash status.
    """

    def __init__(self, game):
        """
        Initialize the dinosaur controller.

        Performs an initial jump to start the game.

        Args:
            game: An instance of the game class controlling Chrome's Dinosaur Game
        """
        self.game = game
        self.logger = logging.getLogger('DinoAI.Dino')

        # Initial jump to start the game
        self.jump()
        sleep(0.2)
        self.logger.debug("Dino controller initialized")

    def jump(self):
        """
        Make the dinosaur jump.

        Delegates to the game's up() method which sends the arrow up key event.
        """
        self.game.up()

    def isCrashed(self):
        """
        Check if the dinosaur has crashed into an obstacle.

        Returns:
            bool: True if the dinosaur has crashed, False otherwise
        """
        return self.game.isCrashed()
