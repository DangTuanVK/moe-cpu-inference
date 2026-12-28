"""Create a long English prompt from POSTMORTEM.md of the original engine. Usage: make_long_prompt.py NUMBER_OF_CHARACTERS"""
import os, sys
p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../dynamic-engram-engine/POSTMORTEM.md")
print("Summarize this text.\n\n" + open(p, encoding="utf8").read().encode("ascii", "ignore").decode()[: int(sys.argv[1])])
