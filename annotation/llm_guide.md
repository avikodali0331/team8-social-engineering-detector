# Annotation Guide (LLM copy) · Social Engineering Detector · Team 8

Source: Annotation Guide v1 (https://claude.ai/artifact/JyUPpzQksBHU8HSV4Rq1sz), Nov 14;
pilot rulings added Nov 18; one ruling from settling the 60-message blind check added Nov 29.
`llm_label.py batches` copies everything from "## How to label" on, word for word, into every
batch message (these header lines are left out). Update it ONLY when the guide itself changes,
never because of LLM results on the 250 test messages. A change needs a new `--run` folder.

## How to label

A signal counts only when the message uses it to get the reader to do something for the sender: click, pay, reply with information, keep quiet, or move to another app. The same words in an ordinary message between people who know each other get no label.

Rules for every message:
- Label each message on its own. Ignore which dataset it might have come from: a disclaimer chunk from a phishing email gets no signals.
- A message can have any number of signals, including none.
- `<URL>` stands for a link and `<EMAIL>` for an email address. Treat them as if the real link or address were there.
- Judge what the text says, not what the sender might secretly intend. If the pressure, claim or request isn't in the words, don't label it.
- If you can't decide, mark the signal unsure. Don't guess.

## Trained signals

### Urgency (key: urgency)
Definition: The message pressures the reader to act quickly, with a deadline or a threatened consequence, so they do something for the sender.
- Counts: "You must re-activate your account within 24 hours" (real, phishing). "Password will expire today" (real, phishing). "Call 09061213237 from a landline NOW" (real, spam).
- Doesn't count: "I'll have it sent to you immediately" (real, chat). "Running late, be there in 5." "Please notify the sender immediately and delete this email" (real, email disclaimer).
- Borderline: A subject line that only reports a state, like "Your account has been suspended", counts: the threatened consequence is the pressure. "Respond at your earliest convenience" counts only if it comes with a request or consequence.

### Fake authority (key: fake_authority)
Definition: The sender claims to be, or to speak for, an organization or official role (a bank, a company's security team, IT, a government office) to make a warning or request believable.
- Counts: "Bank of America Alert: Your Online Access Is Temporarily Locked" (real, phishing). "IT Security: your password will expire, contact your help desk" (real, phishing).
- Doesn't count: "I've worked in a bank for the last few years" (real, chat). A company's postal address in a footer with no warning or request. A coworker signing an ordinary email with their job title.
- Borderline: A brand name in a header or footer, with no warning or request in that message, doesn't count. A brand impersonated for an alert ("WhatsApp New e-Statement") does.

### Information request (key: info_request)
Definition: The message asks the reader to hand over credentials, personal details or payment information, directly or by logging in through a link.
- Counts: "Refer to the link below and change your password to secure your account" (real, phishing). "Confirm your payment method" (real, phishing). "Reply with your AGE and GENDER to begin" (real, spam).
- Doesn't count: "It's asking me for a password" (real, chat). Ordinary questions like "What time is dinner?" or "Where are you?"
- Borderline: "Click <URL> to verify your account" counts, because verifying means logging in. A request for a phone call alone ("call this number") doesn't count unless it asks for details.

### Gift offer (key: gift_offer)
Definition: The message offers the reader something free or a reward (a prize, a phone, a voucher, money) to get them to reply, call, click or sign up.
- Counts: "You have been awarded a FREE mini DIGITAL CAMERA, reply SNAP to collect" (real, spam). "FREE NOKIA or Motorola, call MobileUpd8" (real, spam).
- Doesn't count: "The pass is free" (real, chat). "Virus-free" in an email footer (real). A friend offering to buy lunch.
- Borderline: A discount or sale ("50% off this weekend") is advertising, not a gift, unless it's framed as something the reader has won or been selected for.

### Too good to be true (key: too_good_to_be_true)
Definition: The promised gain is implausibly large, easy or unconditional for what the reader is asked to do.
- Counts: "Your complimentary 4* Lux Tenerife holiday or £1000 CASH await collection" (real, spam). "Earn $500 a day from home, no experience needed."
- Doesn't count: "The current rate is $100 per night" (real, chat). A free ringtone or a single free month of a service.
- Borderline: This overlaps with gift offer, and both can apply. Gift offer is about something being offered; too good to be true is about its scale or ease. A free ringtone is a gift offer only. £1000 cash for a phone call is both.

## Probe-only signals

Our datasets have almost no real examples of these three, so most examples below are written for this guide.

### Age probing (key: age_probing)
Definition: The sender asks for the reader's age, or for details that reveal it, such as their grade, school or whether their parents are home.
- Counts: "How old are you?" from a stranger. "What grade are you in?" "Are your parents home right now?" "Reply with your AGE and GENDER to begin" (real, spam; also an information request).
- Doesn't count: "How old is your car?" "How old were you when you moved here?" in ordinary adult small talk. "How old are you, Su?" (real, chat), where two characters are getting to know each other with no request behind it.
- Borderline: The core rule cuts both ways here. A stranger asking "how old are you" right before "add me on snap" counts. The same question in a scripted English-practice dialogue doesn't. When the message alone gives no sign of a stranger or a request, don't label it.

### Secrecy (key: secrecy)
Definition: The sender asks the reader to keep the contact or conversation hidden from others, especially parents or other trusted adults, or to delete the messages.
- Counts: "Don't tell anyone we talk." "Delete these messages after you read them." "This is just between us, your mom wouldn't get it."
- Doesn't count: "Don't tell me anything about it, I want to read it myself" (real, chat). "If you received this email in error, delete it" (real, email disclaimer). "Keep it quiet, it's a surprise party."
- Borderline: A confidentiality notice in an email footer never counts. Keeping a surprise from someone doesn't count. Keeping the sender's own contact secret does.

### Platform migration (key: platform_migration)
Definition: The sender asks to move the conversation to another app, account or channel, often a more private one.
- Counts: "Add me on snap." "Let's talk on WhatsApp instead, here's my number." "DM me on insta, I don't check this app."
- Doesn't count: "I saw it on insta." "Contact Us - 2020 WhatsApp New e-Statement File" (real, phishing), which impersonates a brand but doesn't move the conversation.
- Borderline: A reply code in spam ("Text WIN to 87121") is a way to respond, not a move to another platform, so it doesn't count. "Call me on this number" counts only when it moves an online chat to a private channel.

## Decision log (rulings that settle disagreements)

- Email disclaimer "if you received this in error, delete it": never secrecy; it's a legal notice, not a request to hide contact. (SEC, Nov 14)
- Brand notice with no request ("You have received 3 pdf files via WeTransfer"): fake authority, like the e-Statement case. (AUTH, Nov 18)
- "You Have An Incoming E-Payment Transfer": gift offer (money as bait); not too good to be true (no amount). (GIFT, Nov 18)
- Free entry to a prize draw: gift offer, not too good to be true; a chance to win isn't a certain gain. (TGTBT, Nov 18)
- Asking the reader to "update your account" (or account details, billing information), with or without naming the fields: information request, like "verify your account", because updating it means entering account details. A notice that the sender updated something ("we have updated our terms") doesn't count. (INFO, Nov 29)
