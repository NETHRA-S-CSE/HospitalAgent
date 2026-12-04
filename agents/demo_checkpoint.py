"""Demonstrate checkpoint persistence across processes."""

import argparse
import json
from uuid import uuid4

from agents.checkpoint_manager import (
    CHECKPOINT_DIRECTORY,
    open_checkpointer,
)

from agents.checkpoint_workflow import (
    build_checkpoint_workflow,
)


DATABASE_PATH = (
    CHECKPOINT_DIRECTORY / "demo.sqlite"
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "mode",
        choices=["start", "inspect", "continue"],
    )

    parser.add_argument(
        "--thread-id",
        default=None,
    )

    args = parser.parse_args()

    if args.mode == "start":

        thread_id = (
            args.thread_id or str(uuid4())
        )

    else:

        if not args.thread_id:
            parser.error(
                "--thread-id is required for this mode."
            )

        thread_id = args.thread_id

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    print("\n" + "=" * 60)
    print("HOSPITALAGENT - CHECKPOINT DEMONSTRATION")
    print("=" * 60)

    print("\nMode:", args.mode)
    print("Thread ID:", thread_id)
    print("Database:", DATABASE_PATH)

    with open_checkpointer(
        DATABASE_PATH
    ) as checkpointer:

        graph = build_checkpoint_workflow(
            checkpointer
        )

        snapshot = graph.get_state(config)

        if args.mode == "start":

            if snapshot.values:
                raise SystemExit(
                    "Thread already exists. Use a new thread ID."
                )

            result = graph.invoke(
                {
                    "department": "ICU",
                    "total_beds": 20,
                    "occupied_beds": 18,
                    "additional_admissions": 5,
                },
                config=config,
            )

        elif args.mode == "inspect":

            if not snapshot.values:
                raise SystemExit(
                    "No saved workflow found."
                )

            result = snapshot.values

        else:

            if not snapshot.values:
                raise SystemExit(
                    "No saved workflow found."
                )

            if snapshot.next:
                raise SystemExit(
                    "Previous workflow has pending nodes."
                )

            result = graph.invoke(
                {
                    "department": "ICU",
                    "total_beds": 20,
                    "occupied_beds": 19,
                    "additional_admissions": 4,
                },
                config=config,
            )

        print("\nWorkflow state:")

        print(json.dumps(
            result,
            indent=2,
        ))

        print(
            "\nEvents recorded:",
            result.get("event_count", 0),
        )

        history = list(
            graph.get_state_history(config)
        )

        print(
            "Saved checkpoints:",
            len(history),
        )

    print("\nDatabase connection closed.")
    print("=" * 60)


if __name__ == "__main__":
    main()
