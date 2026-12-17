# On-Call Handbook

Engineering teams that run production services share an on-call rotation. The goal is that customers get help quickly without anyone burning out.

## The rotation

Each rotation has a primary and a secondary engineer. Shifts last one week and hand over every Monday at 11:00 local time. The primary gets paged first; if they do not acknowledge within 10 minutes, the page goes to the secondary, and after another 10 minutes to the engineering manager on duty.

The schedule is published in the paging tool at least six weeks ahead. If you need to swap a shift, find a replacement yourself, update the schedule, and post the change in your team channel.

## Severity levels

- SEV1: the product is down or customer data is at risk. Acknowledge within 5 minutes, start an incident channel, and post a status page update within 15 minutes.
- SEV2: a major feature is broken or badly degraded for many customers. Acknowledge within 15 minutes.
- SEV3: a minor problem with a workaround. Handle it during working hours.

When in doubt, declare the higher severity. It is easy to downgrade an incident and awkward to explain why a real outage sat at SEV3 for an hour.

## During an incident

For SEV1 and SEV2 incidents, one person acts as incident commander. They coordinate, keep the timeline and decide when to escalate; they should not also be the one debugging. Post updates in the incident channel at least every 30 minutes, even if the update is that nothing has changed.

Escalate early. Paging a second engineer at 3am is fine if you are stuck. Nobody is expected to fix everything alone.

## After an incident

Every SEV1 and SEV2 gets a written post-incident review within five working days. Reviews are blameless: we look for gaps in systems and processes, not for someone to blame. Follow-up actions go into the issue tracker with an owner and a due date.

## Compensation and rest

Engineers on call receive a flat allowance of 250 EUR per week as primary and 125 EUR as secondary. If you are paged between 22:00 and 07:00, you can start late the next day or take the equivalent time off within two weeks; just tell your manager.

Nobody should be on call more than one week in four. If your team is too small for that, talk to your manager about joining a shared rotation.
