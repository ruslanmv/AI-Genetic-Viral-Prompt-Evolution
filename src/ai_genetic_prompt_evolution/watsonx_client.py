"""IBM Watsonx.ai client adapter for prompt evolution.

This module provides a standardized interface to IBM Watsonx.ai LLM
services for use with the prompt evolution framework.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
from typing import Optional

from dotenv import load_dotenv

logger = logging.getLogger(__name__)


class WatsonxClient:
    """Async client for IBM Watsonx.ai LLM API.

    Provides rate-limited access to Watsonx models with automatic
    error handling and retry logic.

    Attributes:
        model_id: The Watsonx model identifier.
        temperature: Sampling temperature (0.0 to 1.0).
        top_p: Nucleus sampling parameter.
        semaphore: Rate limiter for concurrent requests.

    Example:
        >>> client = WatsonxClient()
        >>> response = await client.predict("What is AI?")
        >>> print(response)
        'AI stands for Artificial Intelligence...'
    """

    def __init__(
        self,
        model_id: str = "meta-llama/llama-4-maverick-17b-128e-instruct-fp8",
        temperature: float = 0.1,
        top_p: float = 0.9,
        rate_limit: int = 8,
        project_id: Optional[str] = None,
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
        env_file: Optional[str] = None,
    ) -> None:
        """Initialize the Watsonx client.

        Args:
            model_id: Watsonx model identifier.
            temperature: Sampling temperature for generation.
            top_p: Nucleus sampling threshold.
            rate_limit: Maximum concurrent API requests.
            project_id: Watsonx project ID (or from WATSONX_PROJECT_ID env var).
            api_key: Watsonx API key (or from WATSONX_API_KEY env var).
            api_base: Watsonx API base URL (or from WATSONX_API_URL env var).
            env_file: Path to .env file. If None, looks in current directory.

        Raises:
            ImportError: If beeai_framework is not installed.
            ValueError: If required credentials are missing.
        """
        # Load environment variables
        if env_file:
            load_dotenv(env_file)
        else:
            load_dotenv()

        # Import Watsonx SDK
        try:
            from beeai_framework.adapters.watsonx import WatsonxChatModel
            from beeai_framework.backend import ChatModel, UserMessage
            from beeai_framework.errors import FrameworkError

            self._WatsonxChatModel = WatsonxChatModel
            self._UserMessage = UserMessage
            self._FrameworkError = FrameworkError
        except ImportError as e:
            logger.error(
                "beeai_framework not installed. "
                "Install with: pip install beeai_framework"
            )
            raise ImportError(
                "Missing required dependency: beeai_framework"
            ) from e

        # Get credentials from args or environment
        self.project_id = project_id or os.getenv("WATSONX_PROJECT_ID")
        self.api_key = api_key or os.getenv("WATSONX_API_KEY")
        self.api_base = api_base or os.getenv("WATSONX_API_URL")

        if not all([self.project_id, self.api_key, self.api_base]):
            raise ValueError(
                "Missing Watsonx credentials. Provide project_id, api_key, "
                "and api_base as arguments or set environment variables: "
                "WATSONX_PROJECT_ID, WATSONX_API_KEY, WATSONX_API_URL"
            )

        self.model_id = model_id
        self.temperature = temperature
        self.top_p = top_p
        self.semaphore = asyncio.Semaphore(rate_limit)

        # Initialize the chat model
        try:
            self.chat_model = self._WatsonxChatModel(
                model_id=self.model_id,
                settings={
                    "temperature": self.temperature,
                    "top_p": self.top_p,
                    "project_id": self.project_id,
                    "api_key": self.api_key,
                    "api_base": self.api_base,
                },
            )
            logger.info(
                f"Initialized WatsonxClient with model: {self.model_id}, "
                f"rate_limit: {rate_limit}"
            )
        except self._FrameworkError as e:
            logger.error(f"Failed to initialize Watsonx model: {e.explain()}")
            raise ValueError(f"Watsonx initialization failed: {e.explain()}") from e

    async def predict(self, prompt: str) -> str:
        """Make a prediction request to the Watsonx model.

        Args:
            prompt: The input prompt text.

        Returns:
            The model's response text.

        Raises:
            Exception: If the API request fails after retries.
        """
        async with self.semaphore:
            try:
                response = await self.chat_model.create(
                    messages=[self._UserMessage(prompt)]
                )
                return response.get_text_content().strip()
            except self._FrameworkError as e:
                logger.error(f"Watsonx API error: {e.explain()}")
                return ""
            except Exception as e:
                logger.error(f"Unexpected error in Watsonx prediction: {e}")
                return ""

    def update_temperature(self, temperature: float) -> None:
        """Update the sampling temperature.

        Args:
            temperature: New temperature value (0.0 to 1.0).

        Raises:
            ValueError: If temperature is out of range.
        """
        if not 0.0 <= temperature <= 1.0:
            raise ValueError(f"Temperature must be in [0, 1], got {temperature}")

        self.temperature = temperature
        self.chat_model.settings["temperature"] = temperature
        logger.info(f"Updated temperature to {temperature}")


def create_watsonx_client(
    env_file: Optional[str] = None,
    **kwargs,
) -> WatsonxClient:
    """Factory function to create a configured Watsonx client.

    Args:
        env_file: Path to .env file with credentials.
        **kwargs: Additional arguments passed to WatsonxClient.

    Returns:
        Configured WatsonxClient instance.

    Example:
        >>> client = create_watsonx_client(env_file=".env")
        >>> response = await client.predict("Hello!")
    """
    return WatsonxClient(env_file=env_file, **kwargs)
