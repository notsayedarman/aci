"""ACI Next v2 — Package entry point.

Run individual modules with:
    python -m aci.cli.train    --preset tiny --steps 100
    python -m aci.cli.infer    --checkpoint checkpoints/final_model.pt --prompt "Hello"
    python -m aci.cli.download --stage 1
    python -m aci.cli.export   --preset tiny --output-dir dist
"""
import sys

_COMMANDS = {
    "train": "aci.cli.train:main",
    "infer": "aci.cli.infer:main",
    "download": "aci.cli.download:main",
    "export": "aci.cli.export:main",
}


def main():
    if len(sys.argv) < 2:
        print("ACI Next v2 — Artificial Cognitive Intelligence")
        print()
        print("Available commands:")
        for name in sorted(_COMMANDS):
            print(f"  python -m aci.cli.{name}  [--help]")
        print()
        print("Or use the installed console scripts:")
        print("  aci-train  aci-infer  aci-download  aci-export")
        sys.exit(0)

    name = sys.argv[1]
    if name not in _COMMANDS:
        print(f"Unknown command: {name}")
        print(f"Available: {', '.join(sorted(_COMMANDS))}")
        sys.exit(1)

    module_path, func_name = _COMMANDS[name].rsplit(":", 1)
    module = __import__(module_path, fromlist=[func_name])
    func = getattr(module, func_name)
    sys.argv = [name] + sys.argv[2:]
    func()


if __name__ == "__main__":
    main()
