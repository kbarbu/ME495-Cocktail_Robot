"""Mocktail robot: reads orders from Firestore and makes them one at a time.

Install: add firebase-admin to requirements.txt and install it with your workspace command.
Run:     start the drink services first, then python3 robot.py in a sourced terminal.
Keep serviceAccountKey.json in the same folder. NEVER upload that file to GitHub.
"""
import queue
import subprocess
from pathlib import Path

import firebase_admin
from firebase_admin import credentials, firestore
from google.cloud.firestore_v1.base_query import FieldFilter

KEY = Path(__file__).parent / "serviceAccountKey.json"

# Change these to your real service names
SERVICES = {
    "virgin_sunrise": "/make_virgin_sunrise",
    "paloma": "/make_paloma",
    "shirley_temple": "/make_shirley_temple",
    "citrus_fizz": "/make_citrus_fizz",
}

# For reference only: the amounts (in oz) are set in your ROS services, not here
RECIPES = {
    "virgin_sunrise": {"orange juice": 4, "grenadine": 0.5},
    "paloma": {"grapefruit juice": 2, "sprite": 1, "lime juice": "to taste"},
    "shirley_temple": {"sprite": 4, "grenadine": 0.5},
    "citrus_fizz": {"orange juice": 2, "grapefruit juice": 2, "sprite": 2},
}


def make_drink(drink):
    """Sends a serive call to make the drink"""
    result = subprocess.run(
        ["ros2", "service", "call", SERVICES[drink], "std_srvs/srv/Trigger", "{}"],
        capture_output=True, text=True, timeout=180,  # seconds
    )
    print(result.stdout)
    if result.returncode != 0 or "success=True" not in result.stdout:
        raise RuntimeError(f"Could not make {drink}\n{result.stderr}")


def main():
    """Adds drinks to the database and makes them if possible."""
    firebase_admin.initialize_app(credentials.Certificate(str(KEY)))
    db = firestore.client()
    pending = db.collection("orders").where(filter=FieldFilter("status", "==", "pending"))

    # Skip orders left over from before the program started
    for doc in pending.stream():
        doc.reference.update({"status": "skipped"})

    inbox = queue.Queue()
    seen = set()

    def on_change(docs, changes, read_time):  # Firestore calls this when orders arrive
        new = [c.document for c in changes if c.type.name == "ADDED"]
        for doc in sorted(new, key=lambda d: d.create_time):  # oldest first
            if doc.id not in seen:
                seen.add(doc.id)
                inbox.put(doc)

    watch = pending.on_snapshot(on_change)
    print("Waiting for orders...")

    number = 0
    try:
        while True:
            try:
                doc = inbox.get(timeout=1)
            except queue.Empty:
                continue
            number += 1
            drink = doc.to_dict().get("drink")
            print(f"\norder {number}: {drink}")
            if drink in SERVICES:
                make_drink(drink)
                doc.reference.update({"status": "done"})
                print("Done!")
            else:
                doc.reference.update({"status": "skipped"})
                print("Unknown drink, skipping")
    finally:
        watch.unsubscribe()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped.")