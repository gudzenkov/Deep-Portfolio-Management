"""
Deep Reinforcement Learning Agent for Portfolio Management.

This module implements a Deep Q-Network (DQN) agent for portfolio optimization,
capable of learning optimal asset allocation strategies through reinforcement learning.
"""

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import random
from collections import deque
from typing import Tuple, List, Optional

try:
    from keras.layers import Input, Dense, Flatten, Dropout
    from keras.models import Model
    from keras.regularizers import l2
except ImportError:
    from tensorflow.keras.layers import Input, Dense, Flatten, Dropout
    from tensorflow.keras.models import Model
    from tensorflow.keras.regularizers import l2


class DeepRLAgent:
    """
    Deep Reinforcement Learning Agent for Portfolio Management.

    This agent uses a Deep Q-Network (DQN) to learn optimal portfolio allocation
    strategies. It can handle both long-only and long-short strategies, and uses
    experience replay for stable learning.

    The agent treats portfolio allocation as a reinforcement learning problem where:
    - States: Correlation matrices of asset returns
    - Actions: Portfolio weights for each asset (sit, buy, sell)
    - Rewards: Portfolio returns based on chosen allocations

    Attributes:
        portfolio_size (int): Number of assets in the portfolio
        allow_short (bool): Whether short selling is allowed
        input_shape (tuple): Shape of input correlation matrices
        action_size (int): Number of possible actions per asset (3: sit, buy, sell)
        memory4replay (list): Experience replay buffer
        is_eval (bool): Whether agent is in evaluation mode
        alpha (float): Learning rate for Q-value updates
        gamma (float): Discount factor for future rewards
        epsilon (float): Exploration rate for epsilon-greedy policy
        epsilon_min (float): Minimum exploration rate
        epsilon_decay (float): Decay rate for exploration
        model: Neural network model for Q-value approximation
    """

    def __init__(
        self,
        portfolio_size: int,
        is_eval: bool = False,
        allow_short: bool = True,
        alpha: float = 0.5,
        gamma: float = 0.95,
        epsilon: float = 1.0,
        epsilon_min: float = 0.01,
        epsilon_decay: float = 0.99
    ):
        """
        Initialize the Deep RL Agent.

        Args:
            portfolio_size (int): Number of assets in the portfolio
            is_eval (bool): If True, agent won't explore (no random actions)
            allow_short (bool): If True, allows short selling (negative weights)
            alpha (float): Learning rate for Q-value updates (0.0 to 1.0)
            gamma (float): Discount factor for future rewards (0.0 to 1.0)
            epsilon (float): Initial exploration rate for epsilon-greedy policy
            epsilon_min (float): Minimum exploration rate
            epsilon_decay (float): Decay rate for exploration per episode
        """
        self.portfolio_size = portfolio_size
        self.allow_short = allow_short
        self.input_shape = (portfolio_size, portfolio_size)
        self.action_size = 3  # sit, buy, sell

        self.memory4replay = []
        self.is_eval = is_eval

        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay

        self.model = self._model()

    def _model(self):
        """
        Build the neural network model for Q-value approximation.

        The model takes correlation matrices as input and outputs Q-values
        for each action (sit, buy, sell) for each asset in the portfolio.

        Returns:
            Model: Compiled Keras model
        """
        inputs = Input(shape=self.input_shape)
        x = Flatten()(inputs)
        x = Dense(100, activation='elu')(x)
        x = Dropout(0.5)(x)
        x = Dense(50, activation='elu')(x)
        x = Dropout(0.5)(x)

        # Separate output head for each asset
        predictions = []
        for i in range(self.portfolio_size):
            asset_dense = Dense(self.action_size, activation='linear')(x)
            predictions.append(asset_dense)

        model = Model(inputs=inputs, outputs=predictions)
        model.compile(optimizer='adam', loss='mse')
        return model

    def nn_pred_to_weights(
        self,
        pred: List[np.ndarray],
        allow_short: bool = False
    ) -> Tuple[np.ndarray, Optional[float], float]:
        """
        Convert neural network predictions to portfolio weights.

        Takes the raw Q-values from the neural network and converts them
        into normalized portfolio weights based on the highest Q-value action
        for each asset.

        Args:
            pred (List[np.ndarray]): List of Q-value arrays for each asset
            allow_short (bool): Whether to allow negative weights (short positions)

        Returns:
            Tuple[np.ndarray, Optional[float], float]:
                - Portfolio weights array
                - Minimum adjustment value (for long-only portfolios)
                - Sum of weights before normalization
        """
        weights = np.zeros(len(pred))
        raw_weights = np.argmax(pred, axis=-1)

        saved_min = None

        for e, r in enumerate(raw_weights):
            if r == 0:  # sit
                weights[e] = 0
            elif r == 1:  # buy
                weights[e] = np.abs(pred[e][0][r])
            else:  # sell (r == 2)
                weights[e] = -np.abs(pred[e][0][r])

        if not allow_short:
            # Convert to long-only by shifting all weights to positive
            weights += np.abs(np.min(weights))
            saved_min = np.abs(np.min(weights))
            saved_sum = np.sum(weights)
        else:
            saved_sum = np.sum(np.abs(weights))

        # Normalize weights to sum to 1
        if saved_sum > 0:
            weights /= saved_sum
        else:
            # Fallback to equal weights if all weights are zero
            weights = np.ones(self.portfolio_size) / self.portfolio_size
            saved_sum = 1.0

        return weights, saved_min, saved_sum

    def act(self, state: pd.DataFrame) -> Tuple[np.ndarray, Optional[float], float]:
        """
        Choose portfolio allocation based on current state.

        Uses epsilon-greedy policy: with probability epsilon, chooses random weights,
        otherwise uses the neural network to predict optimal weights.

        Args:
            state (pd.DataFrame): Current state (correlation matrix of returns)

        Returns:
            Tuple[np.ndarray, Optional[float], float]:
                - Portfolio weights array
                - Minimum adjustment value (for long-only portfolios)
                - Sum of weights before normalization
        """
        if not self.is_eval and random.random() <= self.epsilon:
            # Random exploration
            w = np.random.normal(0, 1, size=(self.portfolio_size,))

            saved_min = None

            if not self.allow_short:
                w += np.abs(np.min(w))
                saved_min = np.abs(np.min(w))

            saved_sum = np.sum(np.abs(w))
            if saved_sum > 0:
                w /= saved_sum
            else:
                w = np.ones(self.portfolio_size) / self.portfolio_size
                saved_sum = 1.0

            return w, saved_min, saved_sum

        # Exploit: use neural network prediction
        pred = self.model.predict(np.expand_dims(state.values, 0), verbose=0)
        return self.nn_pred_to_weights(pred, self.allow_short)

    def expReplay(self, batch_size: int) -> None:
        """
        Perform experience replay to train the agent.

        Samples experiences from memory and updates the Q-network using
        the Q-learning update rule with experience replay for stable learning.

        Args:
            batch_size (int): Number of experiences to sample for training
        """
        if len(self.memory4replay) < batch_size:
            return

        def weights_to_nn_preds_with_reward(
            action_weights: np.ndarray,
            reward: np.ndarray,
            Q_star: np.ndarray = None
        ) -> List[np.ndarray]:
            """Convert action weights and rewards to Q-value targets."""
            if Q_star is None:
                Q_star = np.zeros((self.portfolio_size, self.action_size))

            Q = np.zeros((self.portfolio_size, self.action_size))
            for i in range(self.portfolio_size):
                if action_weights[i] == 0:  # sit
                    Q[i][0] = reward[i] + self.gamma * np.max(Q_star[i])
                elif action_weights[i] > 0:  # buy
                    Q[i][1] = reward[i] + self.gamma * np.max(Q_star[i])
                else:  # sell
                    Q[i][2] = reward[i] + self.gamma * np.max(Q_star[i])
            return Q

        def restore_Q_from_weights_and_stats(action: Tuple) -> np.ndarray:
            """Restore original action weights from normalized weights and stats."""
            action_weights, action_min, action_sum = action[0], action[1], action[2]
            action_weights = action_weights * action_sum
            if action_min is not None:
                action_weights = action_weights - action_min
            return action_weights

        # Process all experiences in replay buffer
        for (s, s_, action, reward, done) in self.memory4replay:

            action_weights = restore_Q_from_weights_and_stats(action)
            Q_learned_value = weights_to_nn_preds_with_reward(action_weights, reward)
            s, s_ = s.values, s_.values

            if not done:
                # Q-learning update: reward + gamma * max Q(s', a')
                Q_star = self.model.predict(np.expand_dims(s_, 0), verbose=0)
                Q_learned_value = weights_to_nn_preds_with_reward(
                    action_weights, reward, np.squeeze(Q_star)
                )

            # Reshape Q-values for model training
            Q_learned_value = [xi.reshape(1, -1) for xi in Q_learned_value]
            Q_current_value = self.model.predict(np.expand_dims(s, 0), verbose=0)

            # Blend current and learned Q-values using learning rate alpha
            Q = [
                np.add(a * (1 - self.alpha), q * self.alpha)
                for a, q in zip(Q_current_value, Q_learned_value)
            ]

            # Update Q-network with new optimal values
            self.model.fit(np.expand_dims(s, 0), Q, epochs=1, verbose=0)

        # Decay exploration rate
        if self.epsilon > self.epsilon_min:
            self.epsilon *= self.epsilon_decay

    def remember(
        self,
        state: pd.DataFrame,
        next_state: pd.DataFrame,
        action: Tuple[np.ndarray, Optional[float], float],
        reward: np.ndarray,
        done: bool
    ) -> None:
        """
        Store experience in replay buffer.

        Args:
            state (pd.DataFrame): Current state
            next_state (pd.DataFrame): Next state after action
            action (Tuple): Action taken (weights, min_adj, sum)
            reward (np.ndarray): Reward received
            done (bool): Whether episode is finished
        """
        self.memory4replay.append((state, next_state, action, reward, done))

    def clear_memory(self) -> None:
        """Clear the experience replay buffer."""
        self.memory4replay = []

    def save_model(self, filepath: str) -> None:
        """
        Save the trained model to file.

        Args:
            filepath (str): Path to save the model
        """
        self.model.save(filepath)

    def load_model(self, filepath: str) -> None:
        """
        Load a trained model from file.

        Args:
            filepath (str): Path to the saved model
        """
        from keras.models import load_model
        self.model = load_model(filepath)

    def set_eval_mode(self, is_eval: bool) -> None:
        """
        Set agent to evaluation or training mode.

        Args:
            is_eval (bool): If True, disables exploration
        """
        self.is_eval = is_eval

    def get_epsilon(self) -> float:
        """
        Get current exploration rate.

        Returns:
            float: Current epsilon value
        """
        return self.epsilon

    def set_epsilon(self, epsilon: float) -> None:
        """
        Set exploration rate.

        Args:
            epsilon (float): New epsilon value (0.0 to 1.0)
        """
        self.epsilon = max(self.epsilon_min, min(1.0, epsilon))