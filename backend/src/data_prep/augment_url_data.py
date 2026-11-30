"""
augment_url_data.py - Generate diverse phishing and legitimate URL examples 
to supplement the biased PhiUSIIL dataset.

This generates URLs that exhibit real-world phishing patterns the original 
dataset is completely missing:
  - HTTP phishing URLs (not just HTTPS)
  - Deep paths with login/verify pages
  - Brand impersonation domains
  - Suspicious TLD abuse (.tk, .xyz, .ml, etc.)
  - IP-address based phishing
  - URL shortener abuse
  - Punycode / IDN attacks
  - Long, complex phishing URLs with query parameters

Also generates diverse legitimate URLs to maintain balance.
"""

import os
import random
import pandas as pd

# --- Paths ---
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
PROCESSED_DIR = os.path.join(BASE_DIR, 'data', 'processed')

# ============================================================
# Phishing URL Generation Templates
# ============================================================

# Real brand names targeted by phishing
BRANDS = [
    'paypal', 'apple', 'amazon', 'microsoft', 'google', 'netflix',
    'facebook', 'instagram', 'chase', 'wellsfargo', 'bankofamerica',
    'citibank', 'dropbox', 'icloud', 'outlook', 'yahoo', 'ebay',
    'linkedin', 'twitter', 'whatsapp', 'usps', 'fedex', 'dhl', 'ups'
]

SUSPICIOUS_TLDS = ['.tk', '.ml', '.ga', '.cf', '.gq', '.xyz', '.top',
                   '.buzz', '.info', '.club', '.online', '.site']

LEGIT_TLDS = ['.com', '.org', '.net', '.edu', '.gov', '.io', '.co',
              '.us', '.uk', '.de', '.fr', '.jp', '.au', '.ca']

PHISHING_PATHS = [
    '/login', '/signin', '/verify', '/secure', '/account/verify',
    '/update-info', '/confirm-identity', '/security-check',
    '/login.php', '/signin.html', '/verify-account', '/auth/login',
    '/admin/login', '/secure/update', '/account/security',
    '/password-reset', '/validate', '/unlock-account',
    '/webscr?cmd=_login-run', '/cgi-bin/login',
    '/wp-admin/login.php', '/portal/login',
]

RANDOM_WORDS = [
    'secure', 'verify', 'update', 'login', 'confirm', 'alert',
    'service', 'support', 'help', 'center', 'portal', 'online',
    'web', 'mail', 'cloud', 'sync', 'auth', 'check', 'valid',
]

RANDOM_DOMAIN_PARTS = [
    'xk3jf9', 'a2b4c', 'qwx8m', 'zpl7n', 'r9tk2', 'mv5bx',
    'hy8wd', 'np3fg', 'wt6kr', 'bv2ms', 'cj9pl', 'dx4nq',
    'secure-site', 'web-portal', 'online-auth', 'my-account',
    'login-page', 'verify-now', 'update-info', 'confirm-id',
]

# Real legitimate domains (popular websites)
LEGIT_DOMAINS = [
    'google.com', 'youtube.com', 'facebook.com', 'twitter.com',
    'instagram.com', 'linkedin.com', 'reddit.com', 'wikipedia.org',
    'amazon.com', 'apple.com', 'microsoft.com', 'github.com',
    'stackoverflow.com', 'medium.com', 'nytimes.com', 'bbc.com',
    'cnn.com', 'espn.com', 'weather.com', 'walmart.com',
    'target.com', 'bestbuy.com', 'homedepot.com', 'lowes.com',
    'costco.com', 'etsy.com', 'shopify.com', 'squarespace.com',
    'wordpress.org', 'mozilla.org', 'python.org', 'nodejs.org',
    'docker.com', 'kubernetes.io', 'aws.amazon.com', 'cloud.google.com',
    'azure.microsoft.com', 'heroku.com', 'netlify.com', 'vercel.com',
    'notion.so', 'slack.com', 'zoom.us', 'teams.microsoft.com',
    'dropbox.com', 'box.com', 'drive.google.com', 'onedrive.live.com',
    'trello.com', 'asana.com', 'jira.atlassian.com', 'confluence.atlassian.com',
    'paypal.com', 'stripe.com', 'square.com', 'venmo.com',
    'chase.com', 'wellsfargo.com', 'bankofamerica.com', 'citibank.com',
    'usps.com', 'fedex.com', 'ups.com', 'dhl.com',
]

LEGIT_PATHS = [
    '', '/', '/about', '/contact', '/help', '/support',
    '/products', '/services', '/blog', '/news', '/careers',
    '/docs', '/api', '/pricing', '/features', '/download',
    '/search', '/categories', '/shop', '/cart', '/checkout',
    '/profile', '/settings', '/dashboard', '/account',
    '/articles/2026/best-practices', '/wiki/Main_Page',
    '/dp/B08N5WRWNW', '/questions/12345/how-to',
    '/watch?v=dQw4w9WgXcQ', '/r/programming/comments/abc123',
]


def generate_phishing_urls(n=5000):
    """Generate n diverse phishing URLs using real-world patterns."""
    urls = []
    
    for _ in range(n):
        pattern = random.choice([
            'brand_hyphen',      # paypal-secure-login.com
            'brand_subdomain',   # login.paypal.com.evil.tk
            'brand_suspicious_tld',  # paypal-verify.xyz
            'ip_address',        # http://192.168.x.x/login
            'random_domain',     # xk3jf9.tk/verify
            'brand_typo',        # paypall.com, arnazon.com
            'long_suspicious',   # very-long-suspicious-domain.com/deep/path
            'http_phishing',     # http:// instead of https://
            'double_tld',        # amazon.com.evil.tk
            'query_phishing',    # legitimate-looking.com?redirect=evil
            'shortener',         # bit.ly/3xR4kL
            'credential_harvesting', # secure-banking-login.com/update
        ])
        
        brand = random.choice(BRANDS)
        tld = random.choice(SUSPICIOUS_TLDS)
        path = random.choice(PHISHING_PATHS)
        word = random.choice(RANDOM_WORDS)
        rand_part = random.choice(RANDOM_DOMAIN_PARTS)
        
        if pattern == 'brand_hyphen':
            # paypal-secure-verify.com/login.php
            sep = random.choice(['-', '.'])
            domain = f"{brand}{sep}{word}{sep}{random.choice(RANDOM_WORDS)}"
            tld_choice = random.choice(SUSPICIOUS_TLDS + ['.com', '.net'])
            scheme = random.choice(['http', 'https'])
            url = f"{scheme}://{domain}{tld_choice}{path}"
            
        elif pattern == 'brand_subdomain':
            # login.paypal.com.evil.tk
            sub = random.choice(['login', 'secure', 'verify', 'account', 'www'])
            evil = random.choice(RANDOM_DOMAIN_PARTS[:12])
            url = f"https://{sub}.{brand}.com.{evil}{tld}{path}"
            
        elif pattern == 'brand_suspicious_tld':
            # paypal-verify.xyz
            scheme = random.choice(['http', 'https'])
            suffix = random.choice(['', f'-{word}', f'-{word}-{random.choice(RANDOM_WORDS)}'])
            url = f"{scheme}://{brand}{suffix}{tld}{path}"
            
        elif pattern == 'ip_address':
            # http://192.168.x.x/admin/login
            ip = f"{random.randint(1,223)}.{random.randint(0,255)}.{random.randint(0,255)}.{random.randint(1,254)}"
            port = random.choice(['', f':{random.choice([8080, 8443, 3000, 4443, 9090])}'])
            scheme = random.choice(['http', 'https'])
            url = f"{scheme}://{ip}{port}{path}"
            
        elif pattern == 'random_domain':
            # xk3jf9.tk/verify
            scheme = random.choice(['http', 'https'])
            url = f"{scheme}://{rand_part}{tld}{path}"
            
        elif pattern == 'brand_typo':
            # paypall.com, arnazon.com, goggle.com
            typos = {
                'paypal': ['paypall', 'paypa1', 'paypaI', 'poypal', 'paypol'],
                'amazon': ['arnazon', 'armazon', 'amazom', 'amazn', 'amaz0n'],
                'google': ['goggle', 'gogle', 'googie', 'g00gle', 'gooogle'],
                'apple': ['appIe', 'aple', 'applle', 'appl3', 'aaple'],
                'microsoft': ['mircosoft', 'microsofl', 'microsft', 'micr0soft'],
                'netflix': ['netfIix', 'netfllx', 'netflix1', 'netf1ix'],
                'facebook': ['faceb00k', 'facebok', 'facbook', 'facebock'],
            }
            if brand in typos:
                typo_brand = random.choice(typos[brand])
            else:
                # Generic typo: double a letter or swap two
                typo_brand = brand[:len(brand)//2] + random.choice('1lI0') + brand[len(brand)//2+1:]
            tld_choice = random.choice(['.com', '.net'] + SUSPICIOUS_TLDS)
            scheme = random.choice(['http', 'https'])
            url = f"{scheme}://{typo_brand}{tld_choice}{path}"
            
        elif pattern == 'long_suspicious':
            # very-long-domain-with-many-words.com/deep/nested/path
            words = random.sample(RANDOM_WORDS, min(4, len(RANDOM_WORDS)))
            domain = '-'.join(words)
            tld_choice = random.choice(SUSPICIOUS_TLDS + ['.com'])
            deep_path = '/'.join(random.sample(['admin', 'secure', 'portal', 'login', 'auth', 'verify', 'account'], 3))
            scheme = random.choice(['http', 'https'])
            url = f"{scheme}://{domain}{tld_choice}/{deep_path}"
            
        elif pattern == 'http_phishing':
            # http:// scheme (many real phishing sites don't use HTTPS)
            suffix = random.choice([f'-{word}', f'.{word}', ''])
            tld_choice = random.choice(SUSPICIOUS_TLDS + ['.com', '.net', '.org'])
            url = f"http://{brand}{suffix}{tld_choice}{path}"
            
        elif pattern == 'double_tld':
            # amazon.com.evil.tk
            evil = random.choice(RANDOM_DOMAIN_PARTS[:12])
            url = f"https://{brand}.com.{evil}{tld}{path}"
            
        elif pattern == 'query_phishing':
            # domain.com/page?redirect=http://evil.com
            legit_looking = random.choice(['secure-portal', 'web-login', 'account-center'])
            tld_choice = random.choice(SUSPICIOUS_TLDS + ['.com'])
            query = f"?redirect=http://{brand}.com&token={''.join(random.choices('abcdef0123456789', k=16))}"
            url = f"https://{legit_looking}{tld_choice}/auth{query}"

        elif pattern == 'shortener':
            # http://bit.ly/3xR4kL
            short_domains = ['bit.ly', 'tinyurl.com', 'is.gd', 'rb.gy', 'cutt.ly', 'short.link']
            short_d = random.choice(short_domains)
            slug = ''.join(random.choices('abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789', k=random.choice([6, 7])))
            scheme = random.choice(['http', 'https'])
            url = f"{scheme}://{short_d}/{slug}"

        elif pattern == 'credential_harvesting':
            # secure-banking-login.com/update
            combos = [
                ['secure', 'banking', 'login'],
                ['account', 'verification', 'portal'],
                ['security', 'alert', 'center'],
                ['online', 'banking', 'access'],
                ['verify', 'account', 'update'],
                ['wallet', 'secure', 'connect'],
                ['client', 'service', 'portal'],
                ['banking', 'secure', 'auth'],
            ]
            words = random.choice(combos)
            domain = '-'.join(words)
            tld_choice = random.choice(['.com', '.net', '.org', '.info'] + SUSPICIOUS_TLDS)
            scheme = random.choice(['http', 'https'])
            url = f"{scheme}://{domain}{tld_choice}{path}"
        
        urls.append(url)
    
    return urls


def generate_legitimate_urls(n=5000):
    """Generate n diverse legitimate URLs using real domain patterns."""
    urls = []
    
    for _ in range(n):
        domain = random.choice(LEGIT_DOMAINS)
        path = random.choice(LEGIT_PATHS)
        
        # Sometimes add www.
        if random.random() < 0.3 and not domain.startswith(('www.', 'aws.', 'cloud.', 'drive.', 'teams.')):
            domain = 'www.' + domain
        
        # Most legitimate sites use HTTPS, some don't
        scheme = 'https' if random.random() < 0.85 else 'http'
        
        # Sometimes add query parameters
        query = ''
        if random.random() < 0.2:
            params = random.choice([
                '?q=python+tutorial',
                '?page=2&sort=date',
                '?ref=homepage&utm_source=google',
                '?id=12345',
                '?category=electronics&brand=samsung',
                '?lang=en&region=us',
            ])
            query = params
        
        url = f"{scheme}://{domain}{path}{query}"
        urls.append(url)
    
    return urls


def build_augmented_dataset(n_phishing=8000, n_legit=8000):
    """
    Create the augmented URL dataset by combining:
    1. Original PhiUSIIL data
    2. Generated diverse phishing URLs
    3. Generated diverse legitimate URLs
    """
    print("=" * 60)
    print("  Building Augmented URL Dataset")
    print("=" * 60)
    
    # Load original
    original_path = os.path.join(PROCESSED_DIR, 'url_cleaned.csv')
    original_df = pd.read_csv(original_path)
    original_df = original_df[['URL', 'label']].dropna()
    print(f"\n  Original dataset: {len(original_df)} URLs")
    print(f"    Phishing: {(original_df.label==1).sum()}")
    print(f"    Legit:    {(original_df.label==0).sum()}")
    
    # Generate diverse phishing URLs
    print(f"\n  Generating {n_phishing} diverse phishing URLs...")
    phishing_urls = generate_phishing_urls(n_phishing)
    phishing_df = pd.DataFrame({'URL': phishing_urls, 'label': 1})
    
    # Generate diverse legitimate URLs
    print(f"  Generating {n_legit} diverse legitimate URLs...")
    legit_urls = generate_legitimate_urls(n_legit)
    legit_df = pd.DataFrame({'URL': legit_urls, 'label': 0})
    
    # Combine
    augmented_df = pd.concat([original_df, phishing_df, legit_df], ignore_index=True)
    
    # Shuffle
    augmented_df = augmented_df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    # Remove exact duplicates
    before_dedup = len(augmented_df)
    augmented_df = augmented_df.drop_duplicates(subset='URL').reset_index(drop=True)
    print(f"  Removed {before_dedup - len(augmented_df)} duplicate URLs")
    
    print(f"\n  Augmented dataset: {len(augmented_df)} URLs")
    print(f"    Phishing: {(augmented_df.label==1).sum()} ({(augmented_df.label==1).mean()*100:.1f}%)")
    print(f"    Legit:    {(augmented_df.label==0).sum()} ({(augmented_df.label==0).mean()*100:.1f}%)")
    
    # Save
    out_path = os.path.join(PROCESSED_DIR, 'url_augmented.csv')
    augmented_df.to_csv(out_path, index=False)
    print(f"  Saved to {out_path}")
    
    # Show some samples from the new data
    print("\n  Sample generated phishing URLs:")
    for url in phishing_urls[:10]:
        print(f"    {url}")
    
    print("\n  Sample generated legitimate URLs:")
    for url in legit_urls[:5]:
        print(f"    {url}")
    
    return augmented_df


if __name__ == '__main__':
    build_augmented_dataset()
