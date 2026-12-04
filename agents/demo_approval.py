"""Demonstrate persistent human approval across processes."""

import argparse
import json

from uuid import uuid4

from langgraph.types import Command

from agents.checkpoint_manager import (
    CHECKPOINT_DIRECTORY,
    open_checkpointer,
)

from agents.approval_schemas import ApprovalDecision

from agents.approval_workflow import (
    build_approval_workflow,
)


DATABASE_PATH = (
    CHECKPOINT_DIRECTORY / "approval_demo.sqlite"
)


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "mode",
        choices=[
            "start",
            "inspect",
            "approve",
            "reject",
            "normal",
        ],
    )

    parser.add_argument("--thread-id")

    parser.add_argument(
        "--reviewer-id",
        default="synthetic-reviewer-001",
    )

    parser.add_argument(
        "--reason",
        default=None,
    )

    args = parser.parse_args()

    if args.mode in ["start", "normal"]:

        thread_id = (
            args.thread_id or str(uuid4())
        )

    else:

        if not args.thread_id:

            parser.error("--thread-id is required.")

        thread_id = args.thread_id

    config = {
        "configurable": {
            "thread_id": thread_id
        }
    }

    print("\n" + "=" * 60)
    print("HOSPITALAGENT - HUMAN APPROVAL DEMO")
    print("=" * 60)

    print("\nMode:", args.mode)
    print("Thread ID:", thread_id)

    with open_checkpointer(
        DATABASE_PATH
    ) as saver:

        graph = build_approval_workflow(saver)

        snapshot = graph.get_state(config)

        if args.mode in ["start", "normal"]:

            if snapshot.values:

                raise SystemExit(
                    "Thread already exists. "
                    "Use a new thread ID."
                )

            graph.invoke(
                {
                    "department": "ICU",
                    "total_beds": 20,
                    "occupied_beds": (
                        10
                        if args.mode == "normal"
                        else 18
                    ),
                    "additional_admissions": 5,
                },
                config=config,
            )

        elif args.mode == "inspect":

            if not snapshot.values:

                raise SystemExit(
                    "No saved workflow found."
                )

        else:

            if not snapshot.values:

                raise SystemExit(
                    "No saved workflow found."
                )

            if (
                snapshot.values.get("status")
                != "awaiting_approval"
                or "request_approval" not in snapshot.next
            ):

                raise SystemExit(
                    "Workflow is not awaiting approval."
                )

            proposal = snapshot.values["proposal"]

            decision = ApprovalDecision(
                proposal_id=proposal["proposal_id"],
                decision=args.mode,
                reviewer_id=args.reviewer_id,
                reason=(
                    args.reason
                    or f"Synthetic {args.mode} decision."
                ),
            )

            graph.invoke(
                Command(
                    resume=decision.model_dump()
                ),
                config=config,
            )

        final_snapshot = graph.get_state(config)

        print("\nWorkflow state:")

        print(json.dumps(
            final_snapshot.values,
            indent=2,
        ))

        print(
            "\nPending nodes:",
            list(final_snapshot.next),
        )

        print(
            "Workflow status:",
            final_snapshot.values.get("status"),
        )

        print(
            "Execution performed:",
            final_snapshot.values.get(
                "execution_performed"
            ),
        )

    print("\nDatabase connection closed.")
    print("=" * 60)


if __name__ == "__main__":
    main()
