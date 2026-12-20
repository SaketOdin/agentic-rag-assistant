---
title: Payments On-Call Runbook
acl: engineering
---
# Paging

The payments on-call engineer must acknowledge a Sev1 page within 5 minutes and open an incident channel.

# Escalation

If the incident commander cannot resolve a Sev1 within 30 minutes, escalate to the payments escalation manager, Priya Raman.

# Error codes

Error PAY-5021 means an upstream card processor timeout. Error PAY-4003 means the card was declined by the issuer and needs no action from on-call.

# Mitigation

If PAY-5021 errors exceed 2 percent of requests, enable the failover flag payments.processor.failover to route traffic to the secondary processor. Our card tokenization depends on CloudVendor, so check the CloudVendor status page during any PAY-5021 incident.
