import feedparser
from textblob import TextBlob
from datetime import datetime
import statistics
import requests

class NewsEyes:
    def __init__(self):
        self.sources = [
            "https://cointelegraph.com/rss",
            "https://decrypt.co/feed",
            "https://feeds.feedburner.com/CoinDesk"
        ]
        self.headers = {
            'User-Agent': 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Accept': 'application/xml, text/xml, */*; q=0.01'
        }
        self.last_analysis = None
        
    def fetch_news(self):
        """Fetches latest headlines from RSS feeds."""
        articles = []
        
        for url in self.sources:
            try:
                print(f"Fetching {url}...")
                response = requests.get(url, headers=self.headers, timeout=10)
                if response.status_code != 200:
                    print(f" [WARNING] Failed {url}: Status {response.status_code}")
                    continue
                    
                feed = feedparser.parse(response.content)
                if not feed.entries:
                    print(f" [WARNING] No entries parsed for {url}")
                    continue
                    
                print(f" [SUCCESS] Found {len(feed.entries)} entries.")
                for entry in feed.entries[:5]: # Top 5 from each
                    articles.append({
                        "title": entry.title,
                        "link": entry.link,
                        "published": entry.published if 'published' in entry else "Unknown"
                    })
            except Exception as e:
                print(f" [ERROR] Failed to fetch {url}: {e}")
        return articles

    def analyze_sentiment(self):
        """Analyzes sentiment of top news."""
        articles = self.fetch_news()
        if not articles:
            return 0, []
        
        scores = []
        analyzed_articles = []
        
        for art in articles:
            blob = TextBlob(art['title'])
            polarity = blob.sentiment.polarity
            scores.append(polarity)
            
            # Label
            if polarity > 0.1: tag = "Bullish"
            elif polarity < -0.1: tag = "Bearish"
            else: tag = "Neutral"
            
            analyzed_articles.append({
                "title": art['title'],
                "score": round(polarity, 2),
                "tag": tag
            })
            
        avg_score = statistics.mean(scores) if scores else 0
        self.last_analysis = {
            "timestamp": datetime.now().isoformat(),
            "score": avg_score,
            "articles": analyzed_articles
        }
        return avg_score, analyzed_articles

# Quick Test
if __name__ == "__main__":
    eyes = NewsEyes()
    score, news = eyes.analyze_sentiment()
    print(f"\nMarket Sentiment: {score:.2f}")
    for n in news:
        print(f"[{n['tag']}] {n['title']} ({n['score']})")
