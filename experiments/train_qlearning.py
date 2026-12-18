import argparse
import time
from common import RESULTS, append_csv, line_path
from agents import QLearningAgent, run_episode
from tm_env import EnvConfig, TrackmaniaEnv


def main():
    p = argparse.ArgumentParser()
    p.add_argument("map")
    p.add_argument("--minutes", type=float, default=30.0, help="czas treningu")
    p.add_argument("--episodes", type=int, default=10000, help="maks. liczba epizodów")
    p.add_argument("--alpha", type=float, default=0.1)
    p.add_argument("--gamma", type=float, default=0.98)
    p.add_argument("--eps-start", type=float, default=1.0)
    p.add_argument("--eps-end", type=float, default=0.1)
    p.add_argument("--eps-decay-episodes", type=int, default=60)
    p.add_argument("--eval-every", type=int, default=5)
    p.add_argument("--max-time", type=float, default=60.0)
    p.add_argument("--restart-mode", choices=["race", "editor"], default="race")
    p.add_argument("--resume", action="store_true", help="kontynuuj z zapisanej tablicy Q")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    out_dir = RESULTS / args.map
    out_dir.mkdir(parents=True, exist_ok=True)
    log, q_path = (out_dir / "qlearning_log.csv", out_dir / "q_table.npy")
    agent = QLearningAgent(alpha=args.alpha, gamma=args.gamma, seed=args.seed)
    start_ep = 0
    if args.resume and q_path.exists():
        agent.load(q_path)
        if log.exists():
            start_ep = sum((1 for _ in open(log, encoding="utf-8"))) - 1
        print(f"Wznawiam od epizodu {start_ep}.")
    env = TrackmaniaEnv(
        str(line_path(args.map)),
        config=EnvConfig(max_time_s=args.max_time, restart_mode=args.restart_mode),
    )
    print("Kliknij w okno TrackMania - start za 3 s...")
    time.sleep(3)
    t_end = time.monotonic() + args.minutes * 60
    ep = start_ep
    try:
        while ep < start_ep + args.episodes and time.monotonic() < t_end:
            ep += 1
            frac = min(1.0, (ep - 1) / max(1, args.eps_decay_episodes))
            agent.epsilon = args.eps_start + frac * (args.eps_end - args.eps_start)
            evaluation = ep % args.eval_every == 0
            r = run_episode(env, agent, learn=not evaluation, greedy=evaluation)
            append_csv(
                log,
                {
                    "episode": ep,
                    "mode": "ewaluacja" if evaluation else "trening",
                    "epsilon": round(agent.epsilon, 3),
                    **r,
                },
            )
            print(
                f"ep {ep:4d} {('EVAL ' if evaluation else '     ')}eps {agent.epsilon:.2f}  zwrot {r['return']:8.1f}  postęp {r['progress_frac'] * 100:5.1f}%  czas {r['race_time_s']:6.2f}s  koniec: {r['end']}"
            )
            if ep % 5 == 0:
                agent.save(q_path)
    except KeyboardInterrupt:
        print("Przerwano.")
    finally:
        agent.save(q_path)
        env.close()
    print(f"Log: {log}\nTablica Q: {q_path}")


if __name__ == "__main__":
    main()
