"""Run the k6 load driver inside a Daytona sandbox, with its load tunnelled back to this Mac.

The sandbox joins the tailnet as an ephemeral node (userspace networking, so
no root or TUN device is needed) and runs sshd on its loopback. This Mac then
opens an SSH connection *out* to the sandbox and reverse-forwards only the
sweep's server ports, so k6 in the sandbox reaches the server at
127.0.0.1:<port>. The Mac accepts no inbound connections (Tailscale "shields
up" can stay on), and the server is never exposed to the internet.

    k6 (sandbox) -> 127.0.0.1:<port> -> sshd -> SSH over Tailscale -> this Mac's server

If the tailnet uses Tailnet Lock, the sandbox joins locked out; this Mac
(which must hold a trusted signing key) signs that one sandbox's node key.

Secrets come only from the environment:
    DAYTONA_API_KEY  Daytona API key
    TS_AUTHKEY       ephemeral, pre-approved Tailscale auth key

Requires: pip install -r loadgen/requirements-remote.txt
"""

import json
import os
import shutil
import subprocess
import tempfile
import time
import uuid

K6_VERSION = "v2.4.0"
TS_SOCKET = "/tmp/ts/tailscaled.sock"
SSHD_DIR = "/tmp/sshd"
SSHD_PORT = 2222
WORKDIR = "/tmp/loadgen"

SSHD_CONFIG = """Port {port}
ListenAddress 127.0.0.1
HostKey {dir}/host_ed25519
PidFile {dir}/sshd.pid
AuthorizedKeysFile {dir}/authorized_keys
PasswordAuthentication no
KbdInteractiveAuthentication no
UsePAM no
StrictModes no
AllowTcpForwarding remote
PermitRootLogin prohibit-password
""".format(port=SSHD_PORT, dir=SSHD_DIR)


def _secret(name):
    value = os.environ.get(name, "").strip()
    if not value:
        raise SystemExit("%s is not set (see loadgen/daytona_k6.py)" % name)
    return value


def _tailnet_lock_enabled():
    status = subprocess.run(["tailscale", "lock", "status"], capture_output=True, text=True)
    return status.stdout.startswith("Tailnet Lock is ENABLED")


class DaytonaK6:
    """One sandbox per sweep: build the image, join the tailnet, tunnel the ports, run k6."""

    name = "Daytona sandbox"
    target_host = "127.0.0.1"  # the reverse tunnel's end inside the sandbox

    def __init__(self, script, ports, lifetime_seconds=3600):
        self.script = script
        self.ports = list(ports)
        self.lifetime_seconds = lifetime_seconds
        self.hostname = "inkling-loadgen-" + uuid.uuid4().hex[:6]
        self._client = None
        self._sandbox = None
        self._keydir = None
        self._ssh = None

    def __enter__(self):
        from daytona import Daytona, DaytonaConfig  # optional dependency
        from daytona.v2 import ImageBuilder

        api_key = _secret("DAYTONA_API_KEY")
        authkey = _secret("TS_AUTHKEY")
        image = ImageBuilder.debian_slim().run_commands(
            "apt-get update && apt-get install -y --no-install-recommends"
            " curl ca-certificates openssh-server && rm -rf /var/lib/apt/lists/*",
            "ARCH=$(dpkg --print-architecture) && curl -fsSL"
            " https://github.com/grafana/k6/releases/download/{v}/k6-{v}-linux-$ARCH.tar.gz"
            " | tar -xz -C /usr/local/bin --strip-components=1 k6-{v}-linux-$ARCH/k6".format(v=K6_VERSION),
            "curl -fsSL https://tailscale.com/install.sh | sh",
        )
        self._client = Daytona(DaytonaConfig(api_key=api_key))
        print("== creating Daytona sandbox (k6 %s, tailscale, sshd)" % K6_VERSION, flush=True)
        # The lifecycle timeout deletes the sandbox even if this process dies.
        self._sandbox = self._client.v2.create_from_build(
            image,
            labels={"purpose": "inkling-loadgen"},
            lifecycle_policy={"timeout_seconds": self.lifetime_seconds, "on_timeout": "delete"},
        )
        try:
            address = self._join_tailnet(authkey)
            user = self._start_sshd()
            self._open_tunnel(user, address)
            self._exec("mkdir -p %s" % WORKDIR)
            self._sandbox.fs.upload_file(self.script, WORKDIR + "/chat.js")
        except BaseException:
            self.close()
            raise
        print("   sandbox %s on the tailnet as %s; ports %s tunnelled back"
              % (self._sandbox.id, self.hostname, ",".join(map(str, self.ports))), flush=True)
        return self

    def __exit__(self, *exc):
        self.close()

    def _exec(self, command, env=None, timeout=60):
        result = self._sandbox.exec(command, env=env, timeout=timeout)
        if result.exit_code != 0:
            raise RuntimeError("sandbox command failed (%s): %s"
                               % (command.split()[0], (result.output or "")[-400:]))
        return result

    def _wait(self, command, what, attempts=30):
        for _ in range(attempts):
            if self._sandbox.exec(command, timeout=30).exit_code == 0:
                return
            time.sleep(1.0)
        raise RuntimeError("timed out waiting for " + what)

    def _join_tailnet(self, authkey):
        """Starts tailscaled and joins the tailnet; returns the sandbox's tailnet IPv4."""
        self._sandbox.process.start(
            "mkdir -p /tmp/ts && exec tailscaled --tun=userspace-networking --state=mem:"
            " --socket=%s >/tmp/ts/tailscaled.log 2>&1" % TS_SOCKET, name="tailscaled")
        self._wait("test -S %s" % TS_SOCKET, "tailscaled")
        # The key travels as an environment variable, never inside the command text.
        self._exec('tailscale --socket=%s up --auth-key="$TS_AUTHKEY" --hostname=%s --accept-dns=false'
                   % (TS_SOCKET, self.hostname), env={"TS_AUTHKEY": authkey}, timeout=120)
        address = (self._exec("tailscale --socket=%s ip -4" % TS_SOCKET).output or "").split()[0]
        if _tailnet_lock_enabled():
            # Under Tailnet Lock a new node is locked out until a trusted key
            # signs it. Sign this sandbox's node key only; the auth key stays
            # unsigned, so it cannot admit other nodes.
            status = json.loads(self._exec("tailscale --socket=%s status --json" % TS_SOCKET).stdout)
            signed = subprocess.run(["tailscale", "lock", "sign", status["Self"]["PublicKey"]],
                                    capture_output=True, text=True)
            if signed.returncode != 0:
                raise RuntimeError("tailscale lock sign failed: %s" % (signed.stderr or signed.stdout).strip())
            print("   signed the sandbox's node key with this Mac's Tailnet Lock key", flush=True)
        for _ in range(60):
            ping = subprocess.run(["tailscale", "ping", "-c", "1", "--timeout", "3s", address],
                                  capture_output=True)
            if ping.returncode == 0:
                return address
            time.sleep(1.0)
        raise RuntimeError("this Mac cannot reach the sandbox at %s over the tailnet" % address)

    def _start_sshd(self):
        """Runs sshd on the sandbox's loopback with a throwaway key from this Mac; returns the login user."""
        self._keydir = tempfile.mkdtemp(prefix="inkling-loadgen-")
        key = os.path.join(self._keydir, "id_ed25519")
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", self.hostname, "-f", key],
                       check=True)
        with open(key + ".pub") as f:
            public_key = f.read()
        self._exec("mkdir -p %s && ssh-keygen -q -t ed25519 -N '' -f %s/host_ed25519"
                   " && { mkdir -p /run/sshd 2>/dev/null || true; }" % (SSHD_DIR, SSHD_DIR))
        self._sandbox.fs.write_text(SSHD_DIR + "/sshd_config", SSHD_CONFIG)
        self._sandbox.fs.write_text(SSHD_DIR + "/authorized_keys", public_key)
        self._sandbox.process.start("exec /usr/sbin/sshd -D -e -f %s/sshd_config >%s/sshd.log 2>&1"
                                    % (SSHD_DIR, SSHD_DIR), name="sshd")
        self._wait("bash -c 'echo > /dev/tcp/127.0.0.1/%d'" % SSHD_PORT, "sshd")
        return (self._exec("whoami").output or "root").strip()

    def _open_tunnel(self, user, address):
        """Connects out from this Mac and reverse-forwards each sweep port into the sandbox."""
        cmd = ["ssh", "-N", "-F", "/dev/null", "-i", os.path.join(self._keydir, "id_ed25519"),
               "-p", str(SSHD_PORT),
               "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
               "-o", "LogLevel=ERROR", "-o", "ExitOnForwardFailure=yes",
               "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=4"]
        for port in self.ports:
            cmd += ["-R", "127.0.0.1:%d:127.0.0.1:%d" % (port, port)]
        cmd.append("%s@%s" % (user, address))
        self._ssh = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                     stderr=subprocess.PIPE, text=True)
        probe = "bash -c 'echo > /dev/tcp/127.0.0.1/%d'" % self.ports[0]
        for _ in range(45):
            if self._ssh.poll() is not None:
                raise RuntimeError("ssh tunnel exited: %s" % self._ssh.stderr.read().strip())
            if self._sandbox.exec(probe, timeout=30).exit_code == 0:
                return
            time.sleep(1.0)
        raise RuntimeError("timed out waiting for the ssh tunnel")

    def check(self, port):
        """Fetches /health through the tunnel; returns (ok, detail)."""
        result = self._sandbox.exec("curl -fsS --max-time 20 http://127.0.0.1:%d/health" % port,
                                    timeout=60)
        return result.exit_code == 0, (result.output or "").strip()

    def run(self, k6_env, summary_path, timeout):
        """Runs chat.js in the sandbox, copies its summary to summary_path, returns k6's exit code."""
        if self._ssh is not None and self._ssh.poll() is not None:
            raise RuntimeError("ssh tunnel exited: %s" % self._ssh.stderr.read().strip())
        remote_summary = WORKDIR + "/summary.json"
        env = dict(k6_env, SUMMARY_FILE=remote_summary)
        result = self._sandbox.exec(argv=["k6", "run", "--quiet", WORKDIR + "/chat.js"],
                                    env=env, cwd=WORKDIR, timeout=timeout)
        for line in (result.output or "").strip().splitlines()[-4:]:
            print("   " + line, flush=True)
        try:
            text = self._sandbox.fs.read_text(remote_summary)
            with open(summary_path, "w") as f:
                f.write(text)
            self._sandbox.exec("rm -f %s" % remote_summary, timeout=30)
        except Exception as e:  # a missing summary is reported, not fatal
            print("   WARNING: no k6 summary from the sandbox: %s" % e, flush=True)
        return result.exit_code if result.exit_code is not None else 1

    def close(self):
        if self._ssh is not None:
            self._ssh.terminate()
            try:
                self._ssh.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self._ssh.kill()
            self._ssh = None
        if self._sandbox is not None:
            try:  # leave the tailnet now rather than when the ephemeral node times out
                self._sandbox.exec("tailscale --socket=%s logout" % TS_SOCKET, timeout=30)
            except Exception:
                pass
            try:
                self._sandbox.delete()
                print("   sandbox deleted", flush=True)
            except Exception as e:
                print("   WARNING: sandbox delete failed (its lifecycle timeout will delete it): %s"
                      % e, flush=True)
            self._sandbox = None
        if self._client is not None:
            try:
                self._client.close()
            except Exception:
                pass
            self._client = None
        if self._keydir is not None:
            shutil.rmtree(self._keydir, ignore_errors=True)
            self._keydir = None
