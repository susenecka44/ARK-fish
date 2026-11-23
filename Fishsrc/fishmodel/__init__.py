"""SMAL-like statistical shape model for fish (species shape only, no rig/pose yet)."""
import os

FISHSRC = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PROJECT = os.path.abspath(os.path.join(FISHSRC, ".."))
PLY_DIR = os.path.join(PROJECT, "FishModels", "PlyModels")
BASELINE_PLY = os.path.join(PLY_DIR, "BaselineFish.ply")
MODEL_DIR = os.path.join(FISHSRC, "models")
RESULT_DIR = os.path.join(FISHSRC, "results")
