"""
Game State Manager for Chrome Dinosaur Game.

This module manages the game state, including action execution
and reward calculation for reinforcement learning.
"""

import cv2
import logging

import config


class game_state:
    """
    Class to represent and manage the current state of the Chrome Dinosaur Game.

    Handles:
    - Action execution (jump or no-op)
    - State observation (screenshot capture)
    - Reward calculation based on game events
    """

    def __init__(self, dino, game):
        """
        Initialize the game state manager.

        Args:
            dino: An instance of the dino class controlling the dinosaur's actions
            game: An instance of the game class controlling Chrome's Dinosaur Game
        """
        self.dino = dino
        self.game = game
        self.logger = logging.getLogger('DinoAI.GameState')
        self.logger.debug("GameState initialized")

    def get(self, action, debug=False):
        """
        Perform an action, update the game state, and calculate the reward.

        Reward structure:
        - Base reward: Proportional to current score (encourages survival)
        - Jump penalty: Slightly reduced reward for jumping (discourages unnecessary jumps)
        - Crash penalty: Negative reward inversely proportional to score

        Args:
            action: The action to perform (0=no action, 1=jump)
            debug: If True, display the game state visually

        Returns:
            tuple: (state, reward, game_over)
                - state: Current game screenshot (processed)
                - reward: Calculated reward for this step
                - game_over: Boolean indicating if the game ended
        """
        try:
            score = max(1, self.game.getScore())  # Avoid division by zero
            game_over = False

            # Calculate base reward
            if config.USE_SHAPED_REWARDS:
                reward = config.REWARD_ALIVE_SCALE * score / 10.0
            else:
                reward = 0.01  # Sparse reward for surviving

            # Execute action
            if action == 1:
                self.dino.jump()
                if config.USE_SHAPED_REWARDS:
                    # Slight penalty for jumping to discourage unnecessary jumps
                    reward = config.REWARD_JUMP_PENALTY_SCALE * score / 11.0

            # Get current state
            state = self.game.getScreen()

            # Debug visualization
            if debug:
                self._show_debug(state)

            # Check for crash
            if self.dino.isCrashed():
                game_over = True
                # Negative reward for crashing, less severe for higher scores
                reward = config.REWARD_CRASH_BASE / score
                self.logger.debug(f"Crashed at score {score}")

            return state, reward, game_over

        except Exception as e:
            self.logger.error(f"Error in game state update: {str(e)}")
            # Return safe defaults on error
            return self.game.getScreen(), 0.0, True

    def _show_debug(self, state):
        """
        Display game state for debugging purposes.

        Args:
            state: Current game screenshot
        """
        try:
            cv2.imshow('game', state)
            cv2.waitKey(1)
        except Exception as e:
            self.logger.warning(f"Failed to show debug visualization: {str(e)}")

    def close_debug(self):
        """Close any debug windows."""
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass
