"""
Training Script for Chrome Dinosaur Game AI.

This script initializes and trains a Deep Q-Learning agent to play
Chrome's Dinosaur Game. It supports:
- Training from scratch
- Resuming from a checkpoint
- Configurable hyperparameters via config.py

Usage:
    python train.py                    # Train from scratch
    python train.py -m path/to/model   # Resume from checkpoint
    python train.py --headless         # Train in headless mode
"""

from dino_ai import ai
from gameState import game_state as s
from dino import dino
from game import game, GameError
import argparse
import os
import sys
import logging


def setup_logging():
    """Configure basic logging for startup."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    return logging.getLogger('DinoAI.Train')


def main(model_name=None, headless=False):
    """
    Main function that sets up and trains the AI for Chrome's Dinosaur Game.

    Args:
        model_name: Optional path to pretrained model weights for resuming training
        headless: If True, run browser in headless mode (no GUI)

    Raises:
        ValueError: If model path is provided but file doesn't exist
        GameError: If game initialization fails
    """
    logger = setup_logging()
    logger.info("Starting Dino AI Training")

    # Validate model path if provided
    if model_name and not os.path.isfile(model_name):
        raise ValueError(f"No model file found at {model_name}")

    if model_name:
        logger.info(f"Resuming training from: {model_name}")
    else:
        logger.info("Starting fresh training")

    g = None
    try:
        # Create game instance
        logger.info("Initializing game...")
        g = game(headless=headless)

        # Create dino instance
        logger.info("Initializing dino controller...")
        d = dino(g)

        # Create game state instance
        logger.info("Initializing game state...")
        gs = s(d, g)

        # Create AI bot
        logger.info("Initializing AI agent...")
        bot = ai(g, gs)

        # Start training
        logger.info("Starting training loop...")
        bot.train(name=model_name)

    except GameError as e:
        logger.error(f"Game error: {str(e)}")
        sys.exit(1)
    except KeyboardInterrupt:
        logger.info("Training interrupted by user")
    except Exception as e:
        logger.error(f"Unexpected error: {str(e)}", exc_info=True)
        sys.exit(1)
    finally:
        if g:
            g.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Train AI for Chrome Dinosaur Game.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python train.py                         # Train from scratch
    python train.py -m models/best_model.h5 # Resume from checkpoint
    python train.py --headless              # Train without browser GUI
        """
    )
    parser.add_argument(
        '-m', '--model',
        type=str,
        help='Path to pretrained model weights to resume training'
    )
    parser.add_argument(
        '--headless',
        action='store_true',
        help='Run browser in headless mode (no GUI)'
    )

    args = parser.parse_args()
    main(model_name=args.model, headless=args.headless)
