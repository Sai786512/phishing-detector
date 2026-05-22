"""
Phishing Email Detection Tool
==============================
Run: python app.py
Then open: http://localhost:5000
"""

import re
import json
import pickle
import os
import numpy as np
from flask import Flask, render_template, request, jsonify
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    precision_score, recall_score, f1_score
)
from sklearn.preprocessing import FunctionTransformer
import warnings
warnings.filterwarnings("ignore")

app = Flask(__name__)

# ─────────────────────────────────────────────
# DATASET  (300 samples — 150 phishing + 150 safe)
# ─────────────────────────────────────────────
PHISHING_EMAILS = [
    "URGENT: Your account has been compromised! Click here immediately to verify your identity: http://secure-login-verify.xyz/account",
    "Congratulations! You have won $1,000,000 lottery. Send your bank details to claim your prize now!",
    "Dear valued customer, your PayPal account is suspended. Verify now at http://paypal-secure-verify.com",
    "Your Netflix subscription has expired. Update payment info: http://netflix-billing-update.net/pay",
    "ALERT: Suspicious login detected on your bank account. Confirm identity: http://bankofamerica-verify.xyz",
    "You have a pending package delivery. Pay $2 customs fee: http://fedex-delivery-track.net/pay",
    "Your Apple ID has been locked. Unlock now: http://apple-id-verify.com/unlock",
    "IRS NOTICE: You owe back taxes. Pay immediately to avoid arrest: http://irs-payment.xyz",
    "Your Amazon order is on hold. Confirm shipping address: http://amazon-shipment-verify.net",
    "WINNER! You've been selected for a $500 gift card. Claim at: http://giftcard-winner.xyz/claim",
    "Security breach detected! Your password was leaked. Reset here: http://password-reset-secure.net",
    "Dear user, complete KYC verification or account will be deleted: http://kyc-verify-now.xyz",
    "Your email storage is 99% full. Upgrade FREE: http://email-storage-upgrade.net/free",
    "Urgent: Unusual activity on your credit card. Verify: http://creditcard-fraud-alert.xyz",
    "You have inherited $5,000,000 from a relative. Contact us to claim: inheritance-lawyer@gmail.com",
    "FINAL WARNING: Domain expiry notice. Renew immediately: http://domain-renew-urgent.xyz",
    "Your account password expires today! Update now: http://update-password-secure.net",
    "Exclusive offer! Earn $500/day working from home. Register: http://work-from-home-earn.xyz",
    "Your Social Security Number has been suspended. Call 1-800-555-FAKE immediately.",
    "Bitcoin DOUBLED! Invest $100 get $1000 back guaranteed: http://bitcoin-double.xyz",
    "Microsoft detected a virus on your PC. Call tech support: 1-888-555-FAKE",
    "Your health insurance claim is pending. Verify SSN: http://healthinsurance-verify.xyz",
    "Congratulations! iPhone 15 Pro giveaway winner! Claim: http://iphone-giveaway-winner.net",
    "Action required: Verify your Gmail account within 24 hours: http://gmail-verify-urgent.xyz",
    "HSBC Bank: Your transaction was blocked. Unblock here: http://hsbc-unblock-account.xyz",
    "You have a new voicemail. Listen: http://voicemail-message-secure.net/play",
    "Dropbox: Your files will be deleted in 24 hours. Sign in: http://dropbox-files-rescue.xyz",
    "LinkedIn: Someone viewed your profile! See who: http://linkedin-profile-viewer.net",
    "Zoom meeting invitation from CEO. Join now: http://zoom-meeting-join-secure.xyz",
    "Your Venmo account is restricted. Verify identity: http://venmo-verify-id.net",
    "CRYPTO ALERT: Your wallet was accessed. Secure it: http://crypto-wallet-secure.xyz",
    "Student loan forgiveness approved! Claim $50,000: http://student-loan-forgive.net",
    "Your DocuSign document requires signature. View: http://docusign-document-sign.xyz",
    "Tax refund of $2,847 waiting! Claim now: http://tax-refund-irs.xyz/claim",
    "Job offer: $80/hr remote position. Apply: http://remote-job-offer-legit.xyz",
    "Chase Bank: Transaction declined. Update card: http://chase-card-update.xyz",
    "Your Spotify Premium is about to expire. Renew free: http://spotify-free-renewal.net",
    "Urgent security update needed for your router. Download: http://router-update-urgent.xyz",
    "Western Union: Money waiting for you! Claim: http://westernunion-money-claim.net",
    "COVID relief funds available! Apply: http://covid-relief-funds-gov.xyz",
    "Dear Customer, unusual sign-in attempt. Verify: http://signin-verify-account.xyz",
    "Your PayPal balance is on hold. Confirm: http://paypal-confirm-hold.net",
    "DMCA violation notice! Remove content or face lawsuit: http://dmca-notice-urgent.xyz",
    "Phishing test: Click link to verify your IT compliance: http://it-compliance-check.xyz",
    "Wells Fargo: Your account is locked. Unlock: http://wellsfargo-unlock.xyz",
    "Free MacBook Pro! Survey winner. Ship for free: http://macbook-survey-winner.net",
    "Your subscription renews for $399 today. Cancel: http://cancel-subscription-now.xyz",
    "Sensitive data breach at your workplace. Verify: http://workplace-breach-verify.xyz",
    "Update your beneficiary info or lose pension: http://pension-beneficiary-update.net",
    "FINAL NOTICE: Legal action pending. Pay $500 now: http://legal-action-pay.xyz",
    "Verify your Binance account or funds frozen: http://binance-verify-account.xyz",
    "Your Google account was accessed in Russia. Secure: http://google-security-alert.xyz",
    "USPS delivery failed. Reschedule: http://usps-delivery-reschedule.net/pay",
    "Claim your FREE PS5! Limited offer: http://ps5-free-claim.xyz",
    "Your iCloud is full. Get 50GB FREE: http://icloud-upgrade-free.xyz",
    "Urgent: Reply with your SSN to update your records.",
    "Bank transfer initiated without your knowledge. Stop it: http://bank-transfer-stop.xyz",
    "Secret shopper job! Earn $300/day cash. Apply: http://secret-shopper-job.xyz",
    "Your device is infected! Download security tool: http://device-security-tool.net",
    "Exclusive crypto investment, 500% returns: http://crypto-invest-500percent.xyz",
    "DHL package waiting. Pay duty: http://dhl-customs-duty.xyz",
    "Your email was flagged for spam. Verify: http://email-spam-verify.net",
    "Prize notification: $250,000 check waiting. Claim: http://prize-check-claim.xyz",
    "Emergency account suspension notice. Act NOW: http://account-emergency-verify.xyz",
    "Pension payment pending. Confirm bank details: http://pension-payment-confirm.net",
    "PayPal limit removed! Confirm identity: http://paypal-limit-remove.xyz",
    "Blackmail notice: Pay Bitcoin or photos shared. BTC: 1FfmbHfnpaZjKFvyi1okTjJJusN455paPH",
    "Work from home: Earn $1000/day. No experience. Apply: http://easy-earn-home.xyz",
    "Stimulus check: $1,400 unclaimed. Claim: http://stimulus-unclaimed.xyz",
    "Your data is being sold on dark web. Protect: http://darkweb-protection.net",
    "Norton subscription expired. Renew for FREE: http://norton-free-renew.xyz",
    "FBI cyber division alert: Your IP was flagged. Verify: http://fbi-cyber-alert.xyz",
    "Walmart gift card won! Pick up: http://walmart-giftcard-claim.xyz",
    "Alert: Someone is using your identity. Stop them: http://identity-theft-stop.net",
    "Urgent: Your mortgage is at risk. Contact us: http://mortgage-save-urgent.xyz",
    "OTP verification: Your code is 847261. Do not share. But first verify: http://otp-verify.xyz",
    "Your subscription to adult content was charged $89.99. Dispute: http://dispute-charge-now.xyz",
    "Cloud storage will be deleted. Export data: http://cloud-export-data.xyz",
    "Google: Your drive storage is expiring. Extend free: http://google-storage-extend.net",
    "Reply to claim your inheritance from late Prince Williams.",
    "Zoom: Your account suspended for policy violation: http://zoom-policy-verify.xyz",
    "Free $1000 Amazon voucher for survey: http://amazon-voucher-survey.net",
    "Your computer is broadcasting virus. Fix now: http://virus-fix-now.xyz",
    "Account verification required to avoid suspension: http://account-verify-now.net",
    "SPECIAL OFFER: Double your savings with our investment plan: http://double-savings.xyz",
    "Email account hacked! Reset credentials: http://email-reset-secure.net",
    "Law enforcement notice: Warrant issued for your arrest. Pay fine: http://warrant-pay-fine.xyz",
    "CREDIT SCORE ALERT: Your score dropped 50 points. Check: http://credit-score-check.xyz",
    "Exclusive: You are pre-approved for a $50,000 loan! Apply: http://loan-preapproved.xyz",
    "Verify your WhatsApp account or it will be deleted: http://whatsapp-verify-account.xyz",
    "Unclaimed pension funds: $47,000 waiting. Claim: http://unclaimed-pension.net",
    "Your subscription to VPN service charged $199. Refund: http://vpn-refund-claim.xyz",
    "AMAZON: Unusual order placed. Cancel here: http://amazon-order-cancel-now.xyz",
    "Microsoft 365 license expired. Renew free: http://microsoft365-renew.xyz",
    "Bank loan approved! Get $10,000 today. Confirm: http://loan-approved-now.net",
    "Alert: Compromised credentials found. Change password: http://change-password-secure.xyz",
    "Pending Bitcoin transfer of 0.5 BTC. Confirm: http://bitcoin-transfer-confirm.net",
    "IRS: File amended return for $3,200 refund: http://irs-amended-return.xyz",
    "You have been charged $500. Dispute transaction: http://dispute-500-charge.xyz",
    "COVID vaccine registration: Get $100 gift card. Register: http://vaccine-reward.xyz",
    "Activate your new debit card at: http://debit-card-activate-now.xyz",
    "Emergency: Your email account will be closed in 1 hour: http://email-close-stop.net",
    "Your electricity bill is overdue. Pay now to avoid disconnection: http://electricity-pay-now.xyz",
    "Investment opportunity: 10x returns in 30 days: http://investment-10x-returns.xyz",
    "Urgent wire transfer request from CEO. Please process $50,000 ASAP.",
    "Your TikTok account is suspended. Appeal: http://tiktok-appeal-suspension.xyz",
    "EXCLUSIVE: Limited time offer! Get rich quick scheme guaranteed: http://getrich-quick.xyz",
    "Your streaming service account compromised. Verify: http://streaming-verify.xyz",
    "Free phone upgrade available! Claim: http://free-phone-upgrade.net",
    "Account warning: 3 failed logins. Verify: http://failed-login-verify.xyz",
    "Charity donation receipt: Click to claim tax deduction: http://charity-tax-deduct.xyz",
    "Your annual report is ready. Download now: http://annual-report-download.xyz",
    "Security patch required. Download update: http://security-patch-now.xyz",
    "Winner notification: You've won $10,000 cash. Claim: http://cash-winner-claim.xyz",
    "Final demand: Pay debt of $1,200 or face legal action: http://debt-pay-final.xyz",
    "Verify your crypto wallet to avoid freezing: http://crypto-wallet-verify.xyz",
    "Important: Your digital signature expires today: http://digital-signature-renew.xyz",
    "Account merge required: Link accounts now: http://account-merge-now.xyz",
    "Claim stimulus: $3,200 federal relief available: http://federal-relief-claim.xyz",
    "Your computer needs immediate repair. Call: 1-800-FAKE-TECH",
    "Reward points expiring! Redeem $500 now: http://rewards-redeem-now.xyz",
    "Unusual transaction on your bank account. Verify: http://unusual-transaction-verify.net",
    "Google security alert: Your account is at risk: http://google-account-secure.xyz",
    "Password expires in 24 hours. Update: http://password-update-now.net",
    "Claim your Amazon prime refund: http://amazon-prime-refund.xyz",
    "Charity scam: Donate to help disaster victims: http://charity-donate-help.xyz",
    "You have been awarded a scholarship. Apply: http://scholarship-apply-now.xyz",
    "Verify your business account to continue operations: http://business-verify.xyz",
    "New policy: All employees must verify credentials: http://employee-verify.net",
    "Your car warranty is about to expire. Extend now: http://carwarranty-extend.xyz",
    "Medical alert: Test results available. Verify ID: http://medical-results-verify.net",
    "Download your invoice to avoid service interruption: http://invoice-download-now.xyz",
    "EMERGENCY: Power company shutoff notice. Pay: http://power-shutoff-pay.xyz",
    "Identity verification required for government benefit: http://gov-benefit-verify.xyz",
    "Flash sale: 90% off everything! Limited time: http://flash-sale-90off.xyz",
    "Your background check revealed issues. Clear record: http://background-check-clear.xyz",
    "Exclusive: Join our investment club and earn millions: http://investment-club.xyz",
    "Malware detected on your device. Remove now: http://malware-remove-tool.xyz",
    "Claim your pension benefits before deadline: http://pension-benefits-claim.net",
    "Social media account hacked! Recover: http://social-media-recover.xyz",
    "Your email is being monitored. Secure it: http://email-secure-now.xyz",
    "PRIZE: You won a luxury cruise. Claim: http://luxury-cruise-claim.xyz",
    "Alert: Your profile was viewed 500 times. See who: http://profile-viewers.xyz",
]

SAFE_EMAILS = [
    "Hi team, please find attached the quarterly report for Q3 2024. Let me know if you have any questions.",
    "Your order #12345 has been shipped! Estimated delivery: Tuesday, Nov 12. Track at ups.com",
    "Meeting reminder: Project sync tomorrow at 2 PM in Conference Room B.",
    "Happy Birthday! Wishing you a wonderful day filled with joy and celebration.",
    "The weekly newsletter is ready. This week: tips on productivity and work-life balance.",
    "Your GitHub pull request #42 has been approved and merged into main branch.",
    "Invoice #INV-2024-087 attached. Payment due by December 1, 2024. Thank you for your business.",
    "Hi John, thanks for lunch yesterday! Great catching up. Let's do it again next month.",
    "Reminder: Your dentist appointment is scheduled for Monday at 10:00 AM.",
    "Team, the code review session is moved to Thursday at 3 PM. Please update your calendars.",
    "Your annual subscription has been renewed. Thank you for being a loyal customer.",
    "New comment on your blog post: 'Great article! Very informative and well written.'",
    "Package delivered to your doorstep at 2:34 PM today. Have a great day!",
    "HR Update: Open enrollment for health insurance begins November 1st through November 30th.",
    "Congratulations on your promotion! Your new title is Senior Developer effective December 1.",
    "Research paper accepted for publication in the Journal of Computer Science. Congrats!",
    "Thank you for your donation to the local food bank. Your receipt is attached.",
    "Welcome to the book club! Our first meeting is next Friday at 7 PM at the library.",
    "Your flight confirmation: United Airlines UA 4521, departing Dec 15 at 8:45 AM.",
    "Python 3.12 release notes are now available at python.org. Check out the new features!",
    "Hi Sarah, I've reviewed your proposal and have a few suggestions. Can we schedule a call?",
    "Your tax return has been processed and refund of $842 will be deposited within 5 business days.",
    "Company picnic is this Saturday! Bring your family and enjoy food, games, and fun.",
    "Library book due reminder: 'The Pragmatic Programmer' is due back on November 20.",
    "Slack notification: You have 3 unread messages in #engineering channel.",
    "Welcome aboard! Your first day orientation is Monday at 9 AM. See the attached schedule.",
    "Monthly statement available: Your October 2024 statement is ready to view online.",
    "Sprint retrospective notes attached. Great teamwork this sprint — velocity up 15%!",
    "Your recent survey response has been submitted. Thank you for the feedback.",
    "Conference registration confirmed: PyCon 2025, April 22-24, Pittsburgh, PA.",
    "Thank you for your application. We will review and get back to you within two weeks.",
    "Office is closed on Thanksgiving. We will reopen on Monday. Have a wonderful holiday!",
    "Your gym membership renewal is due next month. Visit the front desk to renew.",
    "Updated project timeline attached. Key milestones and deadlines have been revised.",
    "Your podcast subscription: New episode available — 'How AI is Changing Healthcare'.",
    "Code snippet you requested: here's how to implement binary search in Python.",
    "Hi Mom, hope you're doing well. Coming home for Thanksgiving this year. See you soon!",
    "Employee of the Month: Congratulations to David for exceptional client service!",
    "Your AWS usage report for October: Total charges $47.32. Detailed breakdown attached.",
    "Webinar: Introduction to Machine Learning — register at eventbrite.com/ml-intro",
    "Our team lunch is confirmed for Friday at noon. Italian restaurant on 5th Street.",
    "New Jira ticket assigned to you: BUG-2341 - Fix login page redirect issue. Priority: Medium.",
    "Volunteer opportunity: Local shelter needs help this weekend. Sign up at shelter.org",
    "Your password was successfully changed. If you didn't make this change, contact support.",
    "Course completion certificate attached: 'Advanced SQL for Data Analysis'. Well done!",
    "Good morning! Today's standup is at 9:30 AM. Please update your task statuses beforehand.",
    "Your medical test results are normal. No follow-up required. Have a healthy day!",
    "Project kickoff meeting notes: agreed scope, timeline, and team responsibilities attached.",
    "Happy anniversary! 5 years with our company. Thank you for your dedication and hard work.",
    "Your pull request feedback: add unit tests for the new authentication module, please.",
    "Reminder to submit your timesheet by end of day Friday. Contact HR with any questions.",
    "Book recommendation: 'Clean Code' by Robert Martin — highly relevant to our team's work.",
    "Your Zoom recording from today's client call is available. Link expires in 30 days.",
    "Office supply order placed: pens, notebooks, and printer paper. Expected Friday delivery.",
    "Bug fix deployed to production. Issue #983 is now resolved. Closing the ticket.",
    "Lunch menu for this week: Monday pasta, Tuesday tacos, Wednesday salad, Thursday soup.",
    "Congratulations on completing the marathon! Your finishing time was 3:42:17.",
    "Parent-teacher conference scheduled: November 18 at 4:30 PM. Please confirm attendance.",
    "New documentation published for the REST API. Available at docs.ourcompany.com.",
    "Thank you for your patience during maintenance. All services are now fully restored.",
    "Team building activity: Escape room booked for next Friday. 15 spots available, RSVP soon.",
    "Your Kubernetes cluster is healthy. All pods running normally. No alerts in the last 24h.",
    "Annual performance review cycle begins January. Self-assessment forms due by December 15.",
    "Hi there! Just confirming our coffee meeting for Thursday at 10 AM at Starbucks downtown.",
    "Weekly digest: Top stories in technology, science, and culture this week.",
    "Your freelance invoice has been paid. Thank you! Payment processed via bank transfer.",
    "New version of VS Code released with improved Python debugging and GitHub Copilot features.",
    "Staff meeting agenda for Monday: Q4 planning, budget review, team announcements.",
    "Thank you for registering! Your free trial starts today. No credit card required.",
    "Your feedback helped us improve! Here's what we changed based on your suggestion.",
    "Charity run results: You finished 47th out of 800. Great job raising money for charity!",
    "Internship program open: Applications accepted until December 31. Apply at careers.company.com",
    "New feature deployed: Dark mode is now available in the settings panel. Enjoy!",
    "Company holiday schedule: December 24 through January 1 — full office closure.",
    "Your remote work setup request has been approved. Equipment ships in 3-5 business days.",
    "Reading list for next month's book club: 'Atomic Habits' by James Clear.",
    "Client presentation went really well today! They loved the new product demos.",
    "Your domain name registration has been renewed for another year. No action needed.",
    "Reminder: Submit your expense report by November 30 to ensure timely reimbursement.",
    "Daily standup recap: Team completed user auth module, starting payments integration tomorrow.",
    "Your Figma prototype link: view the updated UI designs for the mobile app redesign.",
    "Code refactor complete — load time improved by 40%. Merged into the develop branch.",
    "Onboarding checklist sent. Please complete all items before your start date on Monday.",
    "Your subscription plan has been updated to the Business tier as requested. Invoice attached.",
    "Lecture notes from today's Advanced Algorithms class have been posted on the course portal.",
    "Your community post received 47 likes and 12 comments. Great engagement this week!",
    "Congratulations! Your research grant application has been approved for $15,000.",
    "Coffee machine in the break room has been repaired. Enjoy your morning coffee!",
    "Your vehicle registration renewal is due in 30 days. Renew at dmv.gov.",
    "Team retrospective: What went well, what to improve, and action items for next sprint.",
    "Your weekly coding challenge solution was correct! Rank: 312 out of 10,000 participants.",
    "Photography club meeting this Saturday at 2 PM. Bring your camera and recent shots.",
    "You have been selected as a panelist for the upcoming tech summit in January 2025.",
    "Security reminder: Please ensure your work laptop is encrypted and keep software updated.",
    "Monthly all-hands meeting recording available on the company intranet. Duration: 45 mins.",
    "Your flight landed safely. Thank you for flying with Delta. See you on your next trip!",
    "Garden club reminder: Plant swap event is this Sunday from 10 AM to 2 PM.",
    "Congratulations! Your paper 'Neural Networks in Healthcare' has 100 citations on Google Scholar.",
    "Welcome to the neighborhood! Potluck dinner is Saturday at 6 PM. Bring your favorite dish.",
    "Your student loan payment of $287 was processed on November 1. Next payment due December 1.",
    "Interview scheduled: Senior Developer role, November 22 at 2 PM via video call.",
    "Team outing recap: Thanks everyone for joining! Great fun at the bowling alley last night.",
    "Your insurance claim #CLM-44821 is under review. Expected resolution within 10 business days.",
    "Product roadmap for 2025 is finalized. Highlights: mobile app, AI features, and API v3.",
    "Tech talk next Wednesday: 'Building Scalable Microservices'. Open to all engineers.",
    "Congratulations! You've earned the 'Top Contributor' badge on Stack Overflow.",
    "Your order is ready for pickup at Store #42. Open until 9 PM tonight.",
    "Monthly neighborhood newsletter: Events, local news, and community updates for November.",
    "Reminder: Team charity fundraiser — donate at company.com/charity by end of month.",
    "Your CI/CD pipeline build #1042 passed all tests. Ready for production deployment.",
    "Great news: Project Alpha launched successfully with zero downtime. Excellent team effort!",
    "New hire orientation reminder: All new employees report to HR at 8:30 AM on Monday.",
    "Quarterly business review scheduled for December 10 at 1 PM. Prepare your department updates.",
    "Your work anniversary is tomorrow — 3 years! Thank you for your contributions.",
    "Reading group: Next book is 'Thinking, Fast and Slow' by Kahneman. See you next month!",
    "Bug bounty submission received. Our security team will review within 5 business days.",
    "Travel itinerary attached for your business trip to San Francisco, November 18-20.",
    "Product demo went great! Client is excited about the new dashboard features.",
    "Your payslip for October 2024 is ready. Login to the HR portal to view.",
    "Office equipment request approved: Standing desk and ergonomic chair ordered.",
    "Career fair next Thursday: 30+ companies hiring! Resume workshop at 10 AM beforehand.",
    "Thank you for completing the employee satisfaction survey. Results will be shared next week.",
    "New Python tutorial series on our internal wiki: 'From Basics to Async Programming'.",
    "Snack fridge restocked! New additions: granola bars, mixed nuts, and sparkling water.",
    "Please review and sign the updated NDA before the client meeting. Due EOD today.",
    "Design review tomorrow at 11 AM. Please review the Figma mockups before the meeting.",
    "Your mentor session with Dr. Kim is confirmed for Friday at 1 PM.",
    "Office parking allocation updated. Please use Lot B starting next Monday.",
    "Congrats to the sales team for hitting 120% of Q3 targets! Celebratory dinner on Friday.",
    "Database migration completed successfully with no data loss. Monitoring continues.",
    "New company policy: Flexible work-from-home up to 3 days a week starting January 1.",
    "Your professional headshots from the company photoshoot are ready to download.",
    "This month's lunch-and-learn: 'Intro to Docker and Containers' — bring your laptop!",
    "Thank you for attending the workshop. Slides and resources emailed to all participants.",
    "Server maintenance scheduled for Sunday 2 AM - 4 AM. Brief service interruption expected.",
    "Please update your emergency contact info in the HR system by end of month.",
    "Congratulations! Your startup pitch won second place at the university innovation contest.",
    "Your bus pass has been renewed for the next quarter. Download from the transit app.",
    "Happy to inform you that your code changes have been deployed to the staging environment.",
    "Annual audit results: All systems compliant. No critical findings. Great job, IT team!",
    "New AI tool integrated into our workflow: GitHub Copilot available to all engineers now.",
]

# ─────────────────────────────────────────────
# FEATURE EXTRACTION
# ─────────────────────────────────────────────
def extract_features(emails):
    """Extract numerical features from email text."""
    features = []
    for email in emails:
        text = email.lower()
        feat = {
            "url_count":        len(re.findall(r'http[s]?://', text)),
            "suspicious_tld":   len(re.findall(r'\.(xyz|net|club|info|biz|online|site|store|click|link|live|buzz)', text)),
            "urgent_words":     len(re.findall(r'\b(urgent|immediately|alert|warning|suspend|expire|verify|confirm|act now|limited|final|emergency|click here)\b', text)),
            "money_words":      len(re.findall(r'\b(free|win|prize|cash|dollar|\$|million|billion|earn|reward|claim|gift|lottery|bonus|profit)\b', text)),
            "threat_words":     len(re.findall(r'\b(arrest|lawsuit|legal|suspended|blocked|frozen|deleted|banned|fraud|breach|compromised|hacked|stolen)\b', text)),
            "personal_request": len(re.findall(r'\b(ssn|social security|bank account|credit card|password|login|pin|cvv|verify your|confirm your|update your)\b', text)),
            "ip_address":       len(re.findall(r'\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b', text)),
            "exclamation":      text.count('!'),
            "all_caps_words":   len(re.findall(r'\b[A-Z]{3,}\b', email)),
            "num_words":        len(text.split()),
            "credential_words": len(re.findall(r'\b(username|email|account|id|identity|credentials)\b', text)),
        }
        features.append(list(feat.values()))
    return np.array(features)

# ─────────────────────────────────────────────
# MODEL TRAINING
# ─────────────────────────────────────────────
MODEL_PATH = "phishing_model.pkl"

def train_model():
    emails = PHISHING_EMAILS + SAFE_EMAILS
    labels = [1] * len(PHISHING_EMAILS) + [0] * len(SAFE_EMAILS)

    X_train, X_test, y_train, y_test = train_test_split(
        emails, labels, test_size=0.2, random_state=42, stratify=labels
    )

    # TF-IDF pipeline
    tfidf_pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(max_features=3000, ngram_range=(1, 2), stop_words="english")),
        ("clf", RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1))
    ])
    tfidf_pipeline.fit(X_train, y_train)
    y_pred = tfidf_pipeline.predict(X_test)

    # Metrics
    acc = accuracy_score(y_test, y_pred)
    cm  = confusion_matrix(y_test, y_pred).tolist()
    cr  = classification_report(y_test, y_pred, target_names=["Safe","Phishing"], output_dict=True)
    cv  = cross_val_score(tfidf_pipeline, emails, labels, cv=5).tolist()

    metrics = {
        "accuracy":    round(acc * 100, 2),
        "precision":   round(precision_score(y_test, y_pred) * 100, 2),
        "recall":      round(recall_score(y_test, y_pred) * 100, 2),
        "f1":          round(f1_score(y_test, y_pred) * 100, 2),
        "confusion_matrix": cm,
        "cv_scores":   [round(s * 100, 2) for s in cv],
        "cv_mean":     round(np.mean(cv) * 100, 2),
        "report":      cr,
        "train_size":  len(X_train),
        "test_size":   len(X_test),
    }

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(tfidf_pipeline, f)

    return tfidf_pipeline, metrics

# Train on startup
print("🔧 Training phishing detection model...")
model, metrics = train_model()
print(f"✅ Model trained! Accuracy: {metrics['accuracy']}%")

# ─────────────────────────────────────────────
# FLASK ROUTES
# ─────────────────────────────────────────────
@app.route("/")
def index():
    return render_template("index.html", metrics=metrics)

@app.route("/predict", methods=["POST"])
def predict():
    data = request.json
    email_text = data.get("email", "").strip()
    if not email_text:
        return jsonify({"error": "No email text provided"}), 400

    prediction = model.predict([email_text])[0]
    proba = model.predict_proba([email_text])[0]

    # Feature analysis
    text = email_text.lower()
    flags = []
    if re.search(r'http[s]?://', text):         flags.append("Contains URLs")
    if re.search(r'\.(xyz|net|club|info|biz|online|site)', text): flags.append("Suspicious domain TLD")
    if re.search(r'\b(urgent|immediately|alert|warning)\b', text): flags.append("Urgency language detected")
    if re.search(r'\b(free|win|prize|cash|\$|million|earn)\b', text): flags.append("Money/prize language")
    if re.search(r'\b(ssn|social security|password|credit card)\b', text): flags.append("Requests sensitive info")
    if re.search(r'\b(arrest|lawsuit|suspended|frozen|hacked)\b', text): flags.append("Threat language")
    if email_text.count('!') > 2:               flags.append("Excessive exclamation marks")
    if len(re.findall(r'\b[A-Z]{3,}\b', email_text)) > 3: flags.append("Excessive capitalization")

    return jsonify({
        "prediction": "Phishing" if prediction == 1 else "Safe",
        "confidence": round(float(max(proba)) * 100, 1),
        "phishing_prob": round(float(proba[1]) * 100, 1),
        "safe_prob":     round(float(proba[0]) * 100, 1),
        "flags":         flags,
        "is_phishing":   bool(prediction == 1),
    })

@app.route("/metrics")
def get_metrics():
    return jsonify(metrics)

@app.route("/sample/<kind>")
def sample(kind):
    import random
    if kind == "phishing":
        return jsonify({"text": random.choice(PHISHING_EMAILS)})
    else:
        return jsonify({"text": random.choice(SAFE_EMAILS)})

if __name__ == "__main__":
    print("\n🚀 Phishing Detection Tool running at: http://localhost:5000\n")
    app.run(debug=True, port=5000)
