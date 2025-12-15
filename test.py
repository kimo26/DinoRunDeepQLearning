"""
Testing Script for Chrome Dinosaur Game AI.

This script loads a trained model and runs it in inference mode
to evaluate performance on the Chrome Dinosaur Game.

Usage:
    python test.py -m path/to/model.h5
    python test.py -m models/best_model.h5 --episodes 10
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
    return logging.getLogger('DinoAI.Test')


def main(model_path=None, headless=False, num_episodes=None):
    """
    Main function that sets up and tests the AI for Chrome's Dinosaur Game.

    Args:
        model_path: Path to the trained model weights (required)
        headless: If True, run browser in headless mode
        num_episodes: Number of episodes to run (None for infinite)

    Raises:
        ValueError: If model path is not provided or file doesn't exist
        GameError: If game initialization fails
    """
    logger = setup_logging()
    logger.info("Starting Dino AI Testing")

    # Validate model path
    if not model_path:
        raise ValueError("Please provide a valid model path using --model flag.")

    if not os.path.isfile(model_path):
        raise ValueError(f"No model file found at {model_path}")

    logger.info(f"Loading model from: {model_path}")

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

        # Test the bot
        logger.info("Starting test loop...")
        bot.test(name=model_path)

    except GameError as e:
        logger.error(f"Game error: {str(e)}")
        sys.exit(1)
    except KeyboardInterrupt:
        logger.info("Testing interrupted by user")
    except Exception as e:
        logger.error(f"Unexpected error: {str(e)}", exc_info=True)
        sys.exit(1)
    finally:
        if g:
            g.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description='Test trained AI for Chrome Dinosaur Game.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python test.py -m models/best_model.h5
    python test.py --model models/checkpoint_ep100_frame5000.h5
    python test.py -m models/best_model.h5 --headless
        """
    )
    parser.add_argument(
        '-m', '--model',
        type=str,
        required=True,
        help='Path to the trained model weights (required)'
    )
    parser.add_argument(
        '--headless',
        action='store_true',
        help='Run browser in headless mode (no GUI)'
    )
    parser.add_argument(
        '--episodes',
        type=int,
        default=None,
        help='Number of episodes to run (default: infinite)'
    )

    args = parser.parse_args()
    main(model_path=args.model, headless=args.headless, num_episodes=args.episodes)
