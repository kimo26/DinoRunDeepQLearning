"""
Configuration file for Deep Q-Learning hyperparameters and settings.

This module contains all configurable parameters for the DQN agent,
including network architecture, training parameters, and exploration settings.
"""

import os

# =============================================================================
# Environment Settings
# =============================================================================

# State representation
STATE_HEIGHT = 60
STATE_WIDTH = 120
STATE_FRAMES = 4  # Number of frames stacked for state representation
NUM_ACTIONS = 2   # 0: do nothing, 1: jump

# Game settings
GAME_URL = 'https://dino-chrome.com/en'
GAME_SPEED = 6
WINDOW_WIDTH = 700
WINDOW_HEIGHT = 700

# Screenshot processing
CROP_HEIGHT = 150
CROP_WIDTH = 300
CANNY_THRESHOLD_1 = 100
CANNY_THRESHOLD_2 = 200

# =============================================================================
# DQN Architecture Settings
# =============================================================================

# Network architecture type: 'standard', 'dueling', 'double', 'dueling_double'
NETWORK_TYPE = 'dueling_double'

# Standard DQN layers
CONV_FILTERS = [32, 64, 64]
CONV_KERNEL_SIZES = [8, 4, 3]
CONV_STRIDES = [4, 2, 1]
DENSE_UNITS = 512

# Dueling DQN specific
DUELING_VALUE_UNITS = 256
DUELING_ADVANTAGE_UNITS = 256

# =============================================================================
# Training Hyperparameters
# =============================================================================

# Learning parameters
LEARNING_RATE = 0.00025
GAMMA = 0.99  # Discount factor
BATCH_SIZE = 32
CLIP_NORM = 1.0

# Experience replay
MAX_MEMORY_LENGTH = 500000
MIN_MEMORY_SIZE = 1000  # Minimum experiences before training starts

# Target network
UPDATE_TARGET_NETWORK = 1000  # Steps between target network updates

# Training frequency
UPDATE_AFTER_ACTIONS = 4  # Train every N actions

# =============================================================================
# Exploration Settings (Epsilon-Greedy)
# =============================================================================

EPSILON_START = 1.0
EPSILON_END = 0.01
EPSILON_DECAY_FRAMES = 100000  # Frames over which to decay epsilon
EPSILON_RANDOM_FRAMES = 500   # Frames of pure random exploration

# =============================================================================
# Prioritized Experience Replay (PER) Settings
# =============================================================================

USE_PER = True  # Enable/disable prioritized replay
PER_ALPHA = 0.6  # Priority exponent (0 = uniform, 1 = full prioritization)
PER_BETA_START = 0.4  # Importance sampling start value
PER_BETA_END = 1.0
PER_BETA_FRAMES = 100000  # Frames to anneal beta
PER_EPSILON = 1e-6  # Small value to avoid zero priorities

# =============================================================================
# Model Saving/Loading
# =============================================================================

MODEL_DIR = 'models'
CHECKPOINT_FREQUENCY = 1000  # Save model every N frames
LOG_FREQUENCY = 100  # Log metrics every N episodes

# Create model directory if it doesn't exist
os.makedirs(MODEL_DIR, exist_ok=True)

# =============================================================================
# Logging Settings
# =============================================================================

LOG_DIR = 'logs'
LOG_LEVEL = 'INFO'  # DEBUG, INFO, WARNING, ERROR, CRITICAL
TENSORBOARD_ENABLED = True

# Create log directory if it doesn't exist
os.makedirs(LOG_DIR, exist_ok=True)

# =============================================================================
# Reward Shaping
# =============================================================================

# Base reward scaling
REWARD_ALIVE_SCALE = 0.1
REWARD_JUMP_PENALTY_SCALE = 0.1
REWARD_CRASH_BASE = -10

# Use shaped rewards (distance-based) or sparse rewards
USE_SHAPED_REWARDS = True

# =============================================================================
# Performance Monitoring
# =============================================================================

# Rolling average window for metrics
ROLLING_AVERAGE_WINDOW = 100

# Early stopping
EARLY_STOPPING_ENABLED = False
EARLY_STOPPING_THRESHOLD = 1000  # Stop if average score exceeds this
EARLY_STOPPING_PATIENCE = 100    # Episodes to wait before stopping
