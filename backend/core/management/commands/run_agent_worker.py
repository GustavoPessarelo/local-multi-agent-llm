"""Consume the persistent chat queue with one worker and lock-contention recovery."""
from time import sleep

from django.core.management.base import BaseCommand
from django.db import close_old_connections, OperationalError

from core.models import ChatRun
from core.runtime import claim_next_run, execute_chat_run
from core.worker import WorkerLease


class Command(BaseCommand):
    help = "Consume queued local chat runs; retry temporary SQLite contention."

    def add_arguments(self, parser):
        parser.add_argument("--once", action="store_true")

    def handle(self, *args, **options):
        lease = WorkerLease()
        if not lease.acquire():
            self.stdout.write("A local worker already owns the queue.")
            return
        self.stdout.write(self.style.SUCCESS("Local agent worker started."))
        run_id = None
        recovered = False
        try:
            while True:
                try:
                    close_old_connections()
                    if not recovered:
                        from core.tools import ensure_builtin_tools
                        ensure_builtin_tools()
                        # The lease proves no previous worker still owns these.
                        ChatRun.objects.filter(status__in=["running", "cancelling"]).update(status="queued")
                        recovered = True
                    if run_id is not None:
                        ChatRun.objects.filter(pk=run_id, status__in=["running", "cancelling"]).update(status="queued")
                        run_id = None
                    run_id = claim_next_run()
                    if run_id is not None:
                        execute_chat_run(run_id)
                    if options["once"]:
                        return
                    run_id = None
                    sleep(0.35)
                except OperationalError as exc:
                    if "locked" not in str(exc).lower() and "busy" not in str(exc).lower():
                        raise
                    self.stderr.write("SQLite is busy; preserving the queued continuation and retrying.")
                    close_old_connections()
                    sleep(0.35)
        finally:
            lease.close()
