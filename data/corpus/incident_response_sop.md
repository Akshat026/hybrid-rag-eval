# Incident Response, Severity Classification & PagerDuty Escalation SOP

**Service Scope:** All Production Tier-0 & Tier-1 Services  
**Document ID:** `incident-response-sop`  
**Owner:** SRE & Incident Command  

## 1. Severity Levels & Response SLAs

| Severity | Definition | Acknowledge SLA | Status Update Cadence |
| :--- | :--- | :--- | :--- |
| **SEV-1** | Total outage, data loss risk, or >25% error rate on Tier-0 checkout/auth/inference APIs | **5 minutes** | Every **15 minutes** |
| **SEV-2** | Major degradation (>5% error rate, p95 latency >3x SLO) with workaround or partial impact | **15 minutes** | Every **30 minutes** |
| **SEV-3** | Minor feature bug, non-critical batch failure, or single-customer issue | **4 hours** | Daily |

## 2. Incident Command Roles (ICS)

1. **Incident Commander (IC):** Owns overall coordination, severity classification, and escalation decisions. The IC does **not** run terminal commands or debug logs directly during SEV-1.
2. **Communications Lead (Comms):** Updates `#incident-status`, internal status page, and customer support macros on the required cadence.
3. **Operations / Subject Matter Expert (SME):** Executes rollback, traffic shifting, feature-flag kill switches, and root-cause debugging.

## 3. Mitigation-First Principle & Blameless Postmortems

- **Mitigate before root-causing:** If a bad deployment correlates within 30 minutes of alert onset, execute a **canary rollback or feature-flag revert immediately** rather than debugging live in production.
- **Postmortem Timeline:** Every SEV-1 and SEV-2 requires a blameless postmortem published within **48 business hours** containing: timeline (UTC), impact quantification (error budget burned), 5-Whys root cause, and tracked preventive action items with owners and due dates.
