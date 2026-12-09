import os
from utils.training import train_single, is_finished, parse_arguments


def main():
    args = parse_arguments()

    for q in range(1, 12):
        output_dir = os.path.join(args["output_dir"], f"q{q}")

        # Skip models that already finished all epochs
        if args["resume"] and is_finished(output_dir, args["epochs"]):
            print(f"Subscore {q} already trained, skipping.")
            continue

        print(f"\n===== Training model for subscore {q} =====\n")
        train_single({**args, "subscores": [q], "output_dir": output_dir})


if __name__ == "__main__":
    main()