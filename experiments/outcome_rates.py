"""Report observed fixed-window application rates from local events without exporting text."""

import argparse
import asyncio
import json
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from itertools import groupby

from pydantic import AwareDatetime, TypeAdapter
from sqlalchemy import select

from resumeanalysis.config import Settings
from resumeanalysis.models import ApplicationEvent, Generation
from resumeanalysis.storage import Storage


def rates(groups, as_of, days):
    counts = defaultdict(Counter)
    for _, records in groups:
        events = sorted(records, key=lambda e: e.occurred)
        sent = next((e for e in events if e.status == "sent" and e.occurred <= as_of), None)
        if sent is None:
            continue
        end = sent.occurred + timedelta(days=days)
        statuses = {e.status for e in events if sent.occurred <= e.occurred <= end}
        for bucket in (counts[(None, None)], counts[(sent.domain, sent.adapter)]):
            if end > as_of:
                bucket["immature"] += 1
                continue
            bucket["mature_sent"] += 1
            bucket["positive"] += bool(statuses & {"test_task", "interview", "offer"})
            bucket["interview"] += "interview" in statuses
            bucket["offer"] += "offer" in statuses
    report = []
    for (domain, adapter), c in counts.items():
        total = c["mature_sent"]
        report.append(
            dict(
                domain=domain,
                adapter=adapter,
                mature_sent=total,
                immature=c["immature"],
                **{
                    f"{key}_rate": c[key] / total if total else None
                    for key in ("positive", "interview", "offer")
                },
            )
        )
    return report


async def run(settings, as_of):
    store = Storage(settings.database_url.get_secret_value())
    try:
        async with store.sessions() as session:
            # Only retrieve the event fields and policy identity needed for aggregates.
            from sqlalchemy import DateTime, cast

            q = (
                select(
                    Generation.generation_id,
                    Generation.payload["normalized"]["domain"].astext.label("domain"),
                    Generation.payload["trace"]["adapter"].astext.label("adapter"),
                    ApplicationEvent.payload["status"].astext.label("status"),
                    cast(
                        ApplicationEvent.payload["occurred"].astext, DateTime(timezone=True)
                    ).label("occurred"),
                )
                .join(ApplicationEvent, Generation.generation_id == ApplicationEvent.generation_id)
                .order_by(Generation.generation_id)
            )
            data = await session.execute(q)
            return rates(
                groupby(data, key=lambda r: r.generation_id), as_of, settings.observation_days
            )
    finally:
        await store.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--as-of", type=TypeAdapter(AwareDatetime).validate_python)
    args = parser.parse_args()
    print(
        json.dumps(
            asyncio.run(run(Settings.from_env(), args.as_of or datetime.now(timezone.utc))),
            indent=2,
        )
    )
