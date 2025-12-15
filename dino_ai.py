"""
Deep Q-Learning AI Agent for Chrome Dinosaur Game.

This module implements an advanced DQN agent with the following features:
- Double DQN for more stable learning
- Dueling DQN architecture for better value estimation
- Prioritized Experience Replay for efficient learning
- Comprehensive logging and monitoring
- Graceful shutdown handling
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Conv2D, Dense, Flatten, Input, Add, Lambda
from tensorflow.keras.models import load_model, Model
from tensorflow.keras.losses import Huber
from tensorflow.keras.optimizers import Adam
import logging
import signal
import sys
import os
from datetime import datetime
from collections import deque
import json

import config


class SumTree:
    """
    Sum Tree data structure for Prioritized Experience Replay.

    A binary tree where parent nodes store the sum of children priorities.
    This allows O(log n) sampling based on priority.
    """

    def __init__(self, capacity):
        """
        Initialize SumTree with given capacity.

        Args:
            capacity: Maximum number of experiences to store
        """
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity - 1)  # Tree nodes
        self.data = np.zeros(capacity, dtype=object)  # Leaf data
        self.write_index = 0
        self.n_entries = 0

    def _propagate(self, idx, change):
        """Propagate priority change up the tree."""
        parent = (idx - 1) // 2
        self.tree[parent] += change
        if parent != 0:
            self._propagate(parent, change)

    def _retrieve(self, idx, s):
        """Find leaf node for given cumulative sum."""
        left = 2 * idx + 1
        right = left + 1

        if left >= len(self.tree):
            return idx

        if s <= self.tree[left]:
            return self._retrieve(left, s)
        else:
            return self._retrieve(right, s - self.tree[left])

    def total(self):
        """Return total priority sum."""
        return self.tree[0]

    def add(self, priority, data):
        """Add experience with given priority."""
        idx = self.write_index + self.capacity - 1
        self.data[self.write_index] = data
        self.update(idx, priority)

        self.write_index += 1
        if self.write_index >= self.capacity:
            self.write_index = 0

        if self.n_entries < self.capacity:
            self.n_entries += 1

    def update(self, idx, priority):
        """Update priority of experience at given index."""
        change = priority - self.tree[idx]
        self.tree[idx] = priority
        self._propagate(idx, change)

    def get(self, s):
        """Get experience for given cumulative sum."""
        idx = self._retrieve(0, s)
        data_idx = idx - self.capacity + 1
        return (idx, self.tree[idx], self.data[data_idx])


class PrioritizedReplayBuffer:
    """
    Prioritized Experience Replay Buffer.

    Samples experiences based on TD-error priority for more efficient learning.
    """

    def __init__(self, capacity, alpha=0.6, beta_start=0.4, beta_frames=100000):
        """
        Initialize prioritized replay buffer.

        Args:
            capacity: Maximum buffer size
            alpha: Priority exponent (0=uniform, 1=full prioritization)
            beta_start: Initial importance sampling weight
            beta_frames: Frames to anneal beta to 1.0
        """
        self.tree = SumTree(capacity)
        self.capacity = capacity
        self.alpha = alpha
        self.beta_start = beta_start
        self.beta_frames = beta_frames
        self.frame = 1
        self.max_priority = 1.0

    def beta_by_frame(self, frame_idx):
        """Compute beta value for given frame (anneals to 1.0)."""
        return min(1.0, self.beta_start + frame_idx * (1.0 - self.beta_start) / self.beta_frames)

    def add(self, state, action, reward, next_state, done):
        """Add experience with max priority."""
        experience = (state, action, reward, next_state, done)
        priority = self.max_priority ** self.alpha
        self.tree.add(priority, experience)

    def sample(self, batch_size):
        """
        Sample batch of experiences based on priority.

        Returns:
            batch: List of experiences
            indices: Tree indices for priority updates
            weights: Importance sampling weights
        """
        batch = []
        indices = []
        priorities = []

        segment = self.tree.total() / batch_size
        beta = self.beta_by_frame(self.frame)
        self.frame += 1

        for i in range(batch_size):
            a = segment * i
            b = segment * (i + 1)
            s = np.random.uniform(a, b)

            idx, priority, data = self.tree.get(s)
            if data is not None and data != 0:
                batch.append(data)
                indices.append(idx)
                priorities.append(priority)

        # Handle edge case where we got fewer samples
        while len(batch) < batch_size and self.tree.n_entries > 0:
            s = np.random.uniform(0, self.tree.total())
            idx, priority, data = self.tree.get(s)
            if data is not None and data != 0:
                batch.append(data)
                indices.append(idx)
                priorities.append(priority)

        # Compute importance sampling weights
        sampling_probabilities = np.array(priorities) / self.tree.total()
        weights = (self.tree.n_entries * sampling_probabilities) ** (-beta)
        weights = weights / weights.max()  # Normalize

        return batch, indices, weights

    def update_priorities(self, indices, td_errors):
        """Update priorities based on TD errors."""
        for idx, td_error in zip(indices, td_errors):
            priority = (abs(td_error) + config.PER_EPSILON) ** self.alpha
            self.tree.update(idx, priority)
            self.max_priority = max(self.max_priority, priority)

    def __len__(self):
        return self.tree.n_entries


class UniformReplayBuffer:
    """Standard uniform experience replay buffer."""

    def __init__(self, capacity):
        """
        Initialize uniform replay buffer.

        Args:
            capacity: Maximum buffer size
        """
        self.buffer = deque(maxlen=capacity)

    def add(self, state, action, reward, next_state, done):
        """Add experience to buffer."""
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        """Sample random batch of experiences."""
        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        batch = [self.buffer[i] for i in indices]
        weights = np.ones(batch_size)  # Uniform weights
        return batch, indices, weights

    def update_priorities(self, indices, td_errors):
        """No-op for uniform buffer."""
        pass

    def __len__(self):
        return len(self.buffer)


class ai:
    """
    Deep Q-Learning AI Agent with advanced features.

    Supports:
    - Standard DQN
    - Double DQN
    - Dueling DQN
    - Prioritized Experience Replay
    """

    def __init__(self, game, game_state):
        """
        Initialize AI agent.

        Args:
            game: Game instance for interaction
            game_state: Game state manager
        """
        self.game = game
        self.game_state = game_state
        self.num_actions = config.NUM_ACTIONS

        # Setup logging
        self._setup_logging()

        # Setup signal handlers for graceful shutdown
        self._setup_signal_handlers()

        # Training state
        self.is_training = False
        self.should_stop = False

        self.logger.info(f"AI Agent initialized with network type: {config.NETWORK_TYPE}")

    def _setup_logging(self):
        """Configure logging system."""
        log_filename = os.path.join(
            config.LOG_DIR,
            f"training_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        )

        logging.basicConfig(
            level=getattr(logging, config.LOG_LEVEL),
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_filename),
                logging.StreamHandler(sys.stdout)
            ]
        )
        self.logger = logging.getLogger('DinoAI')
        self.logger.info(f"Logging initialized. Log file: {log_filename}")

    def _setup_signal_handlers(self):
        """Setup handlers for graceful shutdown."""
        signal.signal(signal.SIGINT, self._signal_handler)
        signal.signal(signal.SIGTERM, self._signal_handler)

    def _signal_handler(self, signum, frame):
        """Handle shutdown signals."""
        self.logger.warning(f"Received signal {signum}. Initiating graceful shutdown...")
        self.should_stop = True

    def create_q_model(self):
        """
        Create Q-network based on configuration.

        Returns:
            Model: Keras model for Q-value estimation
        """
        inputs = Input(shape=(config.STATE_HEIGHT, config.STATE_WIDTH, config.STATE_FRAMES))

        # Convolutional layers
        x = Conv2D(config.CONV_FILTERS[0], config.CONV_KERNEL_SIZES[0],
                   strides=config.CONV_STRIDES[0], activation="relu")(inputs)
        x = Conv2D(config.CONV_FILTERS[1], config.CONV_KERNEL_SIZES[1],
                   strides=config.CONV_STRIDES[1], activation="relu")(x)
        x = Conv2D(config.CONV_FILTERS[2], config.CONV_KERNEL_SIZES[2],
                   strides=config.CONV_STRIDES[2], activation="relu")(x)

        x = Flatten()(x)

        if config.NETWORK_TYPE in ['dueling', 'dueling_double']:
            # Dueling DQN architecture
            # Value stream
            value = Dense(config.DUELING_VALUE_UNITS, activation="relu")(x)
            value = Dense(1)(value)

            # Advantage stream
            advantage = Dense(config.DUELING_ADVANTAGE_UNITS, activation="relu")(x)
            advantage = Dense(self.num_actions)(advantage)

            # Combine streams: Q(s,a) = V(s) + (A(s,a) - mean(A(s,a')))
            # This aggregation helps with identifiability
            q_values = Lambda(
                lambda va: va[0] + (va[1] - tf.reduce_mean(va[1], axis=1, keepdims=True)),
                output_shape=(self.num_actions,)
            )([value, advantage])
        else:
            # Standard DQN architecture
            x = Dense(config.DENSE_UNITS, activation="relu")(x)
            q_values = Dense(self.num_actions)(x)

        model = Model(inputs=inputs, outputs=q_values)
        self.logger.debug(f"Created Q-model with architecture: {config.NETWORK_TYPE}")
        return model

    def _preprocess_state(self, frame):
        """
        Stack frames to create state representation.

        Args:
            frame: Single frame from game

        Returns:
            State array with stacked frames
        """
        state = np.stack([frame] * config.STATE_FRAMES, axis=2)
        return state

    def _update_state(self, state, new_frame):
        """
        Update state by adding new frame and removing oldest.

        Args:
            state: Current state
            new_frame: New frame to add

        Returns:
            Updated state
        """
        new_frame = new_frame.reshape(new_frame.shape[0], new_frame.shape[1], 1)
        return np.append(new_frame, state[:, :, :config.STATE_FRAMES-1], axis=2)

    def test(self, name):
        """
        Test trained model.

        Args:
            name: Path to model weights
        """
        self.logger.info(f"Loading model from: {name}")

        try:
            model = self.create_q_model()
            optimizer = Adam(learning_rate=config.LEARNING_RATE, clipnorm=config.CLIP_NORM)
            loss_function = Huber()

            model.load_weights(name)
            model.compile(loss=loss_function, optimizer=optimizer)

            self.logger.info("Model loaded successfully. Starting test...")

            frame, episode_reward, _ = self.game_state.get(1)
            state = self._preprocess_state(frame)

            episode_count = 0
            total_score = 0

            while not self.should_stop:
                state_tensor = tf.convert_to_tensor(state)
                state_tensor = tf.expand_dims(state_tensor, 0)
                action_probs = model(state_tensor, training=False)
                action = tf.argmax(action_probs[0]).numpy()

                frame_next, reward, done = self.game_state.get(action)
                state = self._update_state(state, frame_next)

                if done:
                    score = self.game.getScore()
                    total_score += score
                    episode_count += 1
                    avg_score = total_score / episode_count

                    self.logger.info(
                        f"Episode {episode_count}: Score = {score}, "
                        f"Average Score = {avg_score:.2f}"
                    )

                    self.game.restart()
                    frame, episode_reward, _ = self.game_state.get(1)
                    state = self._preprocess_state(frame)

            self.logger.info(f"Testing stopped. Total episodes: {episode_count}, "
                           f"Average score: {total_score/max(1, episode_count):.2f}")

        except Exception as e:
            self.logger.error(f"Error during testing: {str(e)}", exc_info=True)
            raise
        finally:
            self._cleanup()

    def train(self, name=None):
        """
        Train the DQN agent.

        Args:
            name: Optional path to pretrained model weights
        """
        self.is_training = True
        self.logger.info("Starting training...")

        try:
            # Initialize models
            model = self.create_q_model()
            model_target = self.create_q_model()

            if name:
                self.logger.info(f"Loading pretrained weights from: {name}")
                model.load_weights(name)
                model_target.load_weights(name)

            # Training parameters
            gamma = config.GAMMA
            epsilon = config.EPSILON_START
            epsilon_min = config.EPSILON_END
            epsilon_decay = (config.EPSILON_START - config.EPSILON_END) / config.EPSILON_DECAY_FRAMES

            optimizer = Adam(learning_rate=config.LEARNING_RATE, clipnorm=config.CLIP_NORM)
            loss_function = Huber()

            # Initialize replay buffer
            if config.USE_PER:
                replay_buffer = PrioritizedReplayBuffer(
                    config.MAX_MEMORY_LENGTH,
                    alpha=config.PER_ALPHA,
                    beta_start=config.PER_BETA_START,
                    beta_frames=config.PER_BETA_FRAMES
                )
                self.logger.info("Using Prioritized Experience Replay")
            else:
                replay_buffer = UniformReplayBuffer(config.MAX_MEMORY_LENGTH)
                self.logger.info("Using Uniform Experience Replay")

            # Metrics tracking
            episode_rewards = deque(maxlen=config.ROLLING_AVERAGE_WINDOW)
            episode_scores = deque(maxlen=config.ROLLING_AVERAGE_WINDOW)
            episode_losses = deque(maxlen=config.ROLLING_AVERAGE_WINDOW)

            frame_count = 0
            episode_count = 0
            best_avg_score = 0

            # Training loop
            while not self.should_stop:
                # Initialize episode
                frame, episode_reward, _ = self.game_state.get(1)
                state = self._preprocess_state(frame)
                done = False
                episode_loss = []

                while not done and not self.should_stop:
                    frame_count += 1

                    # Epsilon-greedy action selection
                    if frame_count < config.EPSILON_RANDOM_FRAMES or np.random.random() < epsilon:
                        action = np.random.randint(self.num_actions)
                    else:
                        state_tensor = tf.convert_to_tensor(state)
                        state_tensor = tf.expand_dims(state_tensor, 0)
                        action_probs = model(state_tensor, training=False)
                        action = tf.argmax(action_probs[0]).numpy()

                    # Decay epsilon
                    epsilon = max(epsilon_min, epsilon - epsilon_decay)

                    # Take action
                    frame_next, reward, done = self.game_state.get(action)
                    state_next = self._update_state(state, frame_next)
                    episode_reward += reward

                    # Store experience
                    replay_buffer.add(state, action, reward, state_next, done)
                    state = state_next

                    # Training step
                    if (frame_count % config.UPDATE_AFTER_ACTIONS == 0 and
                        len(replay_buffer) > config.MIN_MEMORY_SIZE):

                        loss = self._train_step(
                            model, model_target, replay_buffer,
                            optimizer, loss_function, gamma
                        )
                        episode_loss.append(loss)

                    # Update target network
                    if frame_count % config.UPDATE_TARGET_NETWORK == 0:
                        model_target.set_weights(model.get_weights())
                        self.logger.debug(f"Target network updated at frame {frame_count}")

                    # Save checkpoint
                    if frame_count % config.CHECKPOINT_FREQUENCY == 0:
                        self._save_checkpoint(model, frame_count, episode_count)

                # Episode ended
                score = self.game.getScore()
                episode_rewards.append(episode_reward)
                episode_scores.append(score)

                if episode_loss:
                    episode_losses.append(np.mean(episode_loss))

                episode_count += 1

                # Calculate running metrics
                avg_reward = np.mean(episode_rewards)
                avg_score = np.mean(episode_scores)
                avg_loss = np.mean(episode_losses) if episode_losses else 0

                # Log progress
                if episode_count % config.LOG_FREQUENCY == 0 or episode_count <= 10:
                    self.logger.info(
                        f"Episode {episode_count} | Frame {frame_count} | "
                        f"Score: {score} | Avg Score: {avg_score:.2f} | "
                        f"Avg Reward: {avg_reward:.4f} | Avg Loss: {avg_loss:.6f} | "
                        f"Epsilon: {epsilon:.4f} | Buffer: {len(replay_buffer)}"
                    )

                # Save best model
                if avg_score > best_avg_score and episode_count >= config.ROLLING_AVERAGE_WINDOW:
                    best_avg_score = avg_score
                    best_model_path = os.path.join(config.MODEL_DIR, "best_model.h5")
                    model.save_weights(best_model_path)
                    self.logger.info(f"New best model saved with avg score: {best_avg_score:.2f}")

                # Early stopping check
                if (config.EARLY_STOPPING_ENABLED and
                    avg_score >= config.EARLY_STOPPING_THRESHOLD and
                    episode_count >= config.EARLY_STOPPING_PATIENCE):
                    self.logger.info(f"Early stopping triggered. Avg score {avg_score:.2f} >= {config.EARLY_STOPPING_THRESHOLD}")
                    break

                # Restart game for next episode
                self.game.restart()

            # Final save
            self._save_checkpoint(model, frame_count, episode_count, final=True)
            self.logger.info(f"Training completed. Episodes: {episode_count}, Frames: {frame_count}")

        except Exception as e:
            self.logger.error(f"Error during training: {str(e)}", exc_info=True)
            raise
        finally:
            self.is_training = False
            self._cleanup()

    def _train_step(self, model, model_target, replay_buffer, optimizer, loss_function, gamma):
        """
        Perform one training step.

        Args:
            model: Online Q-network
            model_target: Target Q-network
            replay_buffer: Experience replay buffer
            optimizer: Optimizer instance
            loss_function: Loss function
            gamma: Discount factor

        Returns:
            Loss value for this step
        """
        # Sample from replay buffer
        batch, indices, weights = replay_buffer.sample(config.BATCH_SIZE)

        # Unpack batch
        states = np.array([exp[0] for exp in batch])
        actions = np.array([exp[1] for exp in batch])
        rewards = np.array([exp[2] for exp in batch])
        next_states = np.array([exp[3] for exp in batch])
        dones = np.array([exp[4] for exp in batch], dtype=np.float32)
        weights = np.array(weights, dtype=np.float32)

        if config.NETWORK_TYPE in ['double', 'dueling_double']:
            # Double DQN: use online network to select actions, target network to evaluate
            next_q_values_online = model.predict(next_states, verbose=0)
            best_actions = np.argmax(next_q_values_online, axis=1)

            next_q_values_target = model_target.predict(next_states, verbose=0)
            next_q_values = next_q_values_target[np.arange(config.BATCH_SIZE), best_actions]
        else:
            # Standard DQN: use target network for both selection and evaluation
            next_q_values = model_target.predict(next_states, verbose=0)
            next_q_values = np.max(next_q_values, axis=1)

        # Compute target Q-values
        target_q_values = rewards + gamma * next_q_values * (1 - dones)

        # Train step
        masks = tf.one_hot(actions, self.num_actions)

        with tf.GradientTape() as tape:
            q_values = model(states)
            q_action = tf.reduce_sum(tf.multiply(q_values, masks), axis=1)

            # Compute TD errors for prioritized replay
            td_errors = target_q_values - q_action

            # Weighted loss for prioritized replay
            loss = loss_function(target_q_values, q_action)
            weighted_loss = tf.reduce_mean(weights * loss_function(target_q_values, q_action))

        # Apply gradients
        grads = tape.gradient(weighted_loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))

        # Update priorities
        replay_buffer.update_priorities(indices, td_errors.numpy())

        return float(loss)

    def _save_checkpoint(self, model, frame_count, episode_count, final=False):
        """
        Save model checkpoint.

        Args:
            model: Model to save
            frame_count: Current frame count
            episode_count: Current episode count
            final: Whether this is the final checkpoint
        """
        if final:
            checkpoint_name = f"final_model_ep{episode_count}_frame{frame_count}.h5"
        else:
            checkpoint_name = f"checkpoint_ep{episode_count}_frame{frame_count}.h5"

        checkpoint_path = os.path.join(config.MODEL_DIR, checkpoint_name)
        model.save_weights(checkpoint_path)

        # Save training metadata
        metadata = {
            'episode_count': episode_count,
            'frame_count': frame_count,
            'timestamp': datetime.now().isoformat(),
            'network_type': config.NETWORK_TYPE,
            'use_per': config.USE_PER
        }

        metadata_path = checkpoint_path.replace('.h5', '_metadata.json')
        with open(metadata_path, 'w') as f:
            json.dump(metadata, f, indent=2)

        self.logger.info(f"Checkpoint saved: {checkpoint_path}")

    def _cleanup(self):
        """Perform cleanup operations."""
        self.logger.info("Performing cleanup...")
        try:
            if hasattr(self.game, 'close'):
                self.game.close()
                self.logger.info("Game browser closed")
        except Exception as e:
            self.logger.warning(f"Error during cleanup: {str(e)}")
