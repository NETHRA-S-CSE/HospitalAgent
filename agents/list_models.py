
"""
HospitalAgent - Member 1
List available Groq models.
"""

from groq import Groq

from agents.config import get_settings


def main():
    settings = get_settings()

    client = Groq(
        api_key=settings.groq_api_key.get_secret_value()
    )

    try:
        models = client.models.list()

        print("\nAvailable Groq models:")
        print("=" * 60)

        for model in sorted(
            models.data,
            key=lambda item: item.id,
        ):
            print(model.id)

        print("=" * 60)

    except Exception as error:
        print("Error:", type(error).__name__)
        print("Status code:", getattr(error, "status_code", None))


if __name__ == "__main__":
    main()
