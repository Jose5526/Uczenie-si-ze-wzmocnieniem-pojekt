import argparse
import time
from common import RESULTS, append_csv, line_path
from agents import GasAgent, HeuristicAgent, RandomAgent, run_episode
from tm_env import EnvConfig, TrackmaniaEnv

AGENTS = {
    "losowy": lambda: RandomAgent(seed=0),
    "zawsze_gaz": GasAgent,
    "heurystyczny": HeuristicAgent,
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("map")
    p.add_argument("--agents", nargs="+", default=list(AGENTS), choices=list(AGENTS))
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--max-time", type=float, default=60.0, help="limit czasu epizodu [s]")
    p.add_argument("--restart-mode", choices=["race", "editor"], default="race")
    args = p.parse_args()
    out = RESULTS / args.map / "baselines.csv"
    env = TrackmaniaEnv(
        str(line_path(args.map)),
        config=EnvConfig(max_time_s=args.max_time, restart_mode=args.restart_mode),
    )
    print("Kliknij w okno TrackMania - start za 3 s...")
    time.sleep(3)
    try:
        for name in args.agents:
            agent = AGENTS[name]()
            for ep in range(1, args.episodes + 1):
                r = run_episode(env, agent)
                row = {"agent": name, "episode": ep, **r}
                append_csv(out, row)
                print(
                    f"{name:13s} ep {ep:3d}: zwrot {r['return']:8.1f}  postęp {r['progress_frac'] * 100:5.1f}%  czas {r['race_time_s']:6.2f}s  koniec: {r['end']}"
                )
    except KeyboardInterrupt:
        print("Przerwano.")
    finally:
        env.close()
    print(f"Wyniki: {out}")


if __name__ == "__main__":
    main()
