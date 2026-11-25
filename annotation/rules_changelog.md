# Keyword rules changelog · Team 8

The rules make the pool's training labels and are baseline 1. They may only be changed using
the pilot and spot checks of the pool's training split, never the 250-message test set.

## v2 (Nov 25): frozen

**Evidence used**
- The 30 pilot messages with their settled labels: the apps' consensus plus the 3 Nov 18 rulings.
- A spot check of 50 messages from the pool's training split (20 phishing, 14 spam, 6 legit
  email, 5 ham, 5 chat; seed 8). Claude labeled them against the guide; 8 unclear ones were left out.
- Not used: the few test250 messages seen on Nov 18 while estimating coverage (e.g. "Confirm
  account now"). No pattern was added because of them.

**Changes**

| Signal | Change | Why |
|---|---|---|
| Urgency | Consequences framed as something to avoid ("to avoid deactivation", "protect your account from deletion") | Spot check: 6 of 10 urgent messages missed |
| Urgency | "Password / account has expired", "quota / storage exceeded / full", "will not be able to receive", "expires 07/11/04" | Spot check |
| Urgency | All-caps "NOW" (case-sensitive) | Pilot #30, "send the word ENTER to 88877 NOW" |
| Fake authority | "Customer service / care / support" without "team"; "our mail server"; "our clients / customers" | Pilot #6 and #18 |
| Fake authority | Capitalized bank names ("NedBank", "Standard Bank"), "online banking", more brands (Gmail, Google, Yahoo, Facebook, WhatsApp, cPanel, Vodafone, "Orange customer") | Pilot #9, #10; spot check |
| Fake authority | Notice words added to the alert list: "you have received", "pdf files", documents, parcels, deliveries, "claim", "upgrade", "reset", quota or storage | Pilot #17 (WeTransfer); ruling: a brand notice with no request counts |
| Info request | "Reset" accepted as a credential action; "complete this verification"; "Sign in to …" / "please log in" | Spot check: 5 of 7 missed |
| Info request | Two or more typed-out form fields ("Account Number:", "Email Password:", "Card details:") | Spot check #10 |
| Gift offer | "selected / chosen" only with "been" or "are" | False positive in chat: "Have you chosen what to wear?" |
| Gift offer | "… mobile for free", "entitled to a free update", "un-redeemed points" | Spot check #22, #32 |
| Gift offer / TGTBT | "Incoming e-payment transfer" moved from too good to be true to gift offer | Ruling #26 |

**Effect**

| Set | Rules v1 (hits / false alarms) | Rules v2 (hits / false alarms) |
|---|---|---|
| Pilot (30) | Urgency 3/4, fake authority 2/7, info request 5/5, gift offer 3/4; 1 TGTBT false alarm | All found; 0 false alarms |
| Spot check (42 judged) | Urgency 4/10, fake authority 4/6, info request 2/7, gift offer 2/4, TGTBT 2/2 | Urgency 10/10, fake authority 6/6, info request 7/7, gift offer 3/4, TGTBT 2/2; 0 false alarms |
| Normal validation (1,000) | 0.0% flagged | 0.0% flagged |
| All chat (77k) | 0.29% fire | 0.30% fire |
| All ham (4.4k) | 0.52% fire | 0.68% fire |

v2 was written from the pilot and spot-check messages, so its scores there are in-sample and
optimistic. Its fair score is on the 250 test set.

## v1 (Nov 17)
First version, written from Annotation Guide v1.
