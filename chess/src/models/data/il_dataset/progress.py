"""Small shared progress reporter for IL dataset preprocessing."""

from __future__ import annotations

import sys

from tqdm import tqdm


class BuildProgress:
    """Show one live bar per phase, with compact messages in redirected logs."""

    def __init__(self, position=0, announce_start=True):
        self.bar = None
        self.description = ""
        self.position = max(0, int(position))
        self.announce_start = bool(announce_start)

    def start(self, label, total, unit):
        self.close()
        total = max(0, int(total))
        self.description = f"IL dataset | {label}"
        self.bar = tqdm(
            desc=self.description,
            total=total,
            unit=f" {unit}",
            unit_scale=True,
            mininterval=0.5,
            dynamic_ncols=True,
            ascii=True,
            bar_format="{desc} {percentage:3.0f}%|{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}{postfix}]",
            file=sys.stdout,
            disable=None,
            position=self.position,
        )
        if self.bar.disable and self.announce_start:
            print(f"{self.description} started ({total:,} {unit})", flush=True)

    def advance(self, amount):
        if self.bar is not None:
            self.bar.update(amount)

    def status(self, message):
        line = f"IL dataset | {message}"
        if self.bar is not None and not self.bar.disable:
            tqdm.write(line, file=sys.stdout)
        else:
            print(line, flush=True)

    def finish(self, detail=None):
        if self.bar is None:
            return
        bar = self.bar
        if bar.disable:
            suffix = f" - {detail}" if detail else ""
            print(f"{self.description} complete{suffix}", flush=True)
        else:
            bar.update(max(0, bar.total - bar.n))
            if detail:
                bar.set_postfix_str(str(detail), refresh=False)
        self._close_bar(interrupted=False)

    def close(self):
        self._close_bar(interrupted=True)

    def _close_bar(self, interrupted):
        if self.bar is not None:
            bar = self.bar
            description = self.description
            self.bar = None
            bar.close()
            if interrupted and bar.disable:
                print(f"{description} interrupted", flush=True)
