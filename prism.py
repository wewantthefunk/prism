#!/usr/bin/env python
"""CLI entry point for local testing without the web server."""

from prism.detector import SimpleAIChecker


def main() -> None:
    checker = SimpleAIChecker()

    ai_sample = (
        "Artificial intelligence is transforming the world. It allows computers to learn "
        "from data. This technology is used in many industries today. It improves efficiency "
        "and creates new opportunities for businesses everywhere."
    )

    human_sample = (
        "Honestly, I stumbled into coding completely by accident last night, fueled entirely by "
        "iced coffee and sheer panic. It's wild because—Boom! Suddenly my terminal works, "
        "and I felt like a wizard. I don't think an AI could ever replicate that chaotic joy."
    )

    print("\n--- Testing AI Sample ---")
    print(checker.analyze_text(ai_sample))

    print("\n--- Testing Human Sample ---")
    print(checker.analyze_text(human_sample))


if __name__ == "__main__":
    main()
