"""Play heads-up limit hold'em against a trained policy in the browser.

  python scripts/play_server.py --policy results/match_v2main/B_s0/policy.pt
  then open http://localhost:8765

The bot sees exactly what it saw in training: its own cards, the board, the
betting, and statistics of YOUR play earlier in the match. It never sees
your cards. Only the Python standard library is used for the server.
"""
import argparse
import json
import random
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from holdem import game as hg  # noqa: E402
from holdem import match  # noqa: E402

RANKS, SUITS = "23456789TJQKA", "cdhs"
STREET = ["Preflop", "Flop", "Turn", "River"]


def card(c):
    return {"rank": RANKS[hg.rank(c)], "suit": SUITS[hg.suit(c)]}


# Bots offered in the browser (name -> checkpoint). The best seed of each run.
BOTS = {
    "SS+CV-GRPO (최고 성능)": "results/match_v2main/AB_s3/policy.pt",
    "CV-GRPO (제안 방법)": "results/match_v2main/B_s8/policy.pt",
    "CV-GRPO, 탐색 강화 (entropy 0.05)": "results/match_v2ent/B_e05_s2/policy.pt",
}


class Session:
    def __init__(self, policy, n_hands=20, seed=None, bot_name=""):
        self.pol, self.n, self.bot_name = policy, n_hands, bot_name
        self.match_id = random.getrandbits(32)
        self.rnd = random.Random(seed)
        self.stats = match.OppStats()          # statistics of the human, seen by the bot
        self.k, self.total, self.hands = -1, 0.0, []
        self.next_hand()

    # bot seat alternates exactly as in training; the human takes the other seat
    @property
    def bot(self):
        return self.k & 1

    @property
    def human(self):
        return 1 - self.bot

    def next_hand(self):
        if self.k + 1 >= self.n:
            return
        self.k += 1
        self.g = hg.Game(hg.random_deal(self.rnd))
        self.log, self.probs, self.result = [], None, None
        self.bot_moves()

    def bot_moves(self):
        g = self.g
        while not g.done and g.player == self.bot:
            x = match.learner_obs(self.pol, g, self.bot, self.stats, self.k, self.n)
            with torch.no_grad():
                p = self.pol.log_probs(torch.from_numpy(x[None]), torch.tensor([g.legal_mask()])).exp()[0]
            self.probs = [round(float(v), 3) for v in p]
            a = match._sample(self.probs, self.rnd)
            self.record("bot", a)
        if g.done and self.result is None:
            self.finish()

    def record(self, who, a):
        g = self.g
        facing = g.facing_bet()
        name = ["Fold", "Call" if facing else "Check", "Raise" if facing or g.round == 0 else "Bet"][a]
        street = g.round
        g.step(a)
        self.log.append({"who": who, "action": name, "street": STREET[street]})
        if not g.done and g.round != street:
            self.log.append({"who": "dealer", "action": f"{STREET[g.round]} dealt", "street": STREET[g.round]})

    def human_acts(self, a):
        g = self.g
        if g.done or g.player != self.human or not g.legal_mask()[a]:
            return
        self.record("you", a)
        self.bot_moves()
        if g.done and self.result is None:
            self.finish()

    def finish(self):
        g = self.g
        r = g.payoff(self.human)
        self.total += r
        luck = match.hand_luck(g.deal, g.history, self.human, "station", random.Random(0), include_opp=False)
        self.result = {"you": r, "showdown": g.folder < 0,
                       "card_luck": round(luck, 2), "luck_adjusted": round(r - luck, 2)}
        self.hands.append(r)
        self.stats.update(g.deal, g.history, self.bot)

    def state(self, reveal):
        g = self.g
        vis = 5 if (g.done and g.folder < 0) else hg.BOARD_VISIBLE[g.round]
        show_bot = g.done and (g.folder < 0 or reveal)
        mask = g.legal_mask() if (not g.done and g.player == self.human) else (False, False, False)
        facing = g.facing_bet() if not g.done else False
        return {
            "hand_key": f"{self.match_id}-{self.k}",
            "bot_name": self.bot_name, "bots": list(BOTS),
            "hand": self.k + 1, "n_hands": self.n, "match_over": g.done and self.k + 1 >= self.n,
            "you_position": "Small blind" if self.human == 0 else "Big blind",
            "you_cards": [card(c) for c in g.hole(self.human)],
            "bot_cards": [card(c) for c in g.hole(self.bot)] if show_bot else None,
            "board": [card(c) for c in g.deal[4:4 + vis]],
            "street": STREET[min(g.round, 3)], "pot": g.contrib[0] + g.contrib[1],
            "you_in": g.contrib[self.human], "bot_in": g.contrib[self.bot],
            "to_call": max(0, g.contrib[self.bot] - g.contrib[self.human]),
            "bet_size": hg.BET_SIZE[min(g.round, 3)],
            "legal": list(mask), "facing": facing, "your_turn": any(mask),
            "log": self.log, "bot_probs": self.probs, "result": self.result,
            "total": self.total, "history": self.hands,
            "bot_reads": {
                "베팅이 없을 때 레이즈 비율": round((self.stats.raise_free + 1) / (self.stats.dec_free + 3), 2),
                "베팅을 받았을 때 레이즈 비율": round((self.stats.raise_bet + 1) / (self.stats.dec_bet + 3), 2),
                "베팅을 받았을 때 폴드 비율": round((self.stats.fold_bet + 1) / (self.stats.dec_bet + 3), 2),
            },
        }


def make_handler(bots, html):
    pols = {name: match.load_policy(ROOT / path) for name, path in bots.items()}
    first = next(iter(pols))
    box = {"s": Session(pols[first], bot_name=first)}

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, body, ctype="application/json"):
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                return self.send(200, html, "text/html; charset=utf-8")
            if self.path.startswith("/api/state"):
                return self.send(200, box["s"].state("reveal=1" in self.path))
            self.send(404, {"error": "not found"})

        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n) or b"{}")
            s = box["s"]
            if self.path == "/api/new":
                name = body.get("bot") if body.get("bot") in pols else first
                box["s"] = s = Session(pols[name], int(body.get("hands", 20)), bot_name=name)
            elif self.path == "/api/act":
                s.human_acts(int(body["action"]))
            elif self.path == "/api/next":
                if s.g.done:
                    s.next_hand()
            return self.send(200, s.state(bool(body.get("reveal"))))

    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", default="", help="play only against this checkpoint")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    bots = {"custom": args.policy} if args.policy else {k: v for k, v in BOTS.items() if (ROOT / v).exists()}
    html = (ROOT / "web/play.html").read_bytes()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(bots, html))
    print("bots:", ", ".join(bots), f"\nopen http://localhost:{args.port}  (Ctrl+C to stop)")
    server.serve_forever()


if __name__ == "__main__":
    main()
