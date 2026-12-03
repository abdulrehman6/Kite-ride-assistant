"""Chat with the assistant in the terminal (no server needed).

Usage:  python cli.py [--user sara] [--thread my-thread]
Commands:  /new  start a new thread   /memories  show saved facts   /quit
"""
import argparse
import uuid

from app.assistant import Assistant


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", default="default")
    parser.add_argument("--thread", default=None)
    args = parser.parse_args()

    assistant = Assistant.from_settings()
    thread_id = args.thread or str(uuid.uuid4())
    print(f"user={args.user} thread={thread_id}\nType /new, /memories or /quit.\n")

    try:
        while True:
            message = input("you > ").strip()
            if not message:
                continue
            if message == "/quit":
                break
            if message == "/new":
                thread_id = str(uuid.uuid4())
                print(f"(new thread {thread_id})\n")
                continue
            if message == "/memories":
                print(*(f"  - {m}" for m in assistant.memories(args.user)) or ["  (none)"], sep="\n")
                continue

            for event in assistant.stream(message, thread_id, args.user):
                if event["type"] == "route":
                    print(f"[{event['route']}] ", end="", flush=True)
                elif event["type"] == "tool":
                    print(f"(used {event['name']}) ", end="", flush=True)
                elif event["type"] == "token":
                    print(event["content"], end="", flush=True)
            print("\n")
    except (KeyboardInterrupt, EOFError):
        pass
    finally:
        assistant.close()


if __name__ == "__main__":
    main()
