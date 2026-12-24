"""Runs many cases in one process, so a whole comparison opens one GPU device.

The process reads a case a line from stdin, its fields separated by tabs, and prints
"case done CODE" after each. A mini host and the CLI (`--cases`) both speak this.
"""
import subprocess


class Batch:
    def __init__(self, command, env=None):
        self.process = subprocess.Popen([str(part) for part in command], env=env, text=True, bufsize=1,
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    def run(self, name, *fields):
        """Runs one case. A case that fails, or ends the process, raises with its name."""
        try:
            self.process.stdin.write("\t".join(str(field) for field in fields) + "\n")
            self.process.stdin.flush()
        except OSError:
            pass  # The process has ended; its exit code is read below.
        for line in self.process.stdout:
            if line.startswith("case done "):
                code = int(line.split()[2])
                if code:
                    raise AssertionError(f"{name}: failed with code {code}")
                return
            print(line, end="", flush=True)
        code = self.process.wait()
        raise AssertionError(f"{name}: the process ended with code {code & 0xffffffff:#x}")

    def close(self):
        """Ends the process. A crash on its way out raises."""
        self.process.stdin.close()
        rest = self.process.stdout.read()
        code = self.process.wait()
        assert code == 0, f"after the last case: the process ended with code {code & 0xffffffff:#x}\n{rest}"
