"""
Financial News Sentiment Analyzer
Uses TextBlob + custom financial lexicon for lightweight sentiment analysis.
No GPU required. Instant results. Easy to explain to teachers.
"""
from datetime import datetime, timedelta

try:
    from textblob import TextBlob
except ImportError:
    TextBlob = None

# Custom financial sentiment lexicon — boosts domain-specific words
BULLISH_WORDS = {
    'upgrade', 'beat', 'record', 'high', 'growth', 'profit', 'surge', 'rally',
    'outperform', 'buy', 'bullish', 'positive', 'strong', 'gain', 'rise',
    'exceed', 'dividend', 'expansion', 'milestone', 'upside', 'momentum',
    'breakout', 'accumulate', 'overweight', 'target', 'recommend'
}

BEARISH_WORDS = {
    'downgrade', 'miss', 'crash', 'fall', 'loss', 'decline', 'sell', 'bearish',
    'negative', 'weak', 'drop', 'underperform', 'cut', 'warning', 'risk',
    'concern', 'slowdown', 'underweight', 'reduce', 'trouble', 'debt',
    'lawsuit', 'probe', 'investigation', 'penalty', 'fine', 'fraud'
}


def _score_headline(title: str) -> float:
    """
    Scores a single headline from -1.0 (very bearish) to +1.0 (very bullish).
    Combines TextBlob polarity with financial lexicon boost.
    """
    if not title:
        return 0.0
    
    words = set(title.lower().split())
    
    # Financial lexicon score
    bull_count = len(words & BULLISH_WORDS)
    bear_count = len(words & BEARISH_WORDS)
    lexicon_score = (bull_count - bear_count) * 0.3  # ±0.3 per word
    
    # TextBlob NLP score
    nlp_score = 0.0
    if TextBlob is not None:
        try:
            blob = TextBlob(title)
            nlp_score = blob.sentiment.polarity  # -1 to +1
        except Exception:
            pass
    
    # Combined: 50% lexicon + 50% NLP
    combined = (lexicon_score * 0.5) + (nlp_score * 0.5)
    return max(-1.0, min(1.0, combined))


def analyze_sentiment(headlines: list) -> dict:
    """
    Analyzes a list of news headlines and returns sentiment summary.
    
    Args:
        headlines: list of dicts with 'title' key (and optionally 'published_date')
    
    Returns:
        dict with: positive_count, negative_count, neutral_count,
                   overall_score, article_count, recent_trend,
                   scored_headlines (list of {title, score, label})
    """
    if not headlines:
        return {
            'positive_count': 0,
            'negative_count': 0,
            'neutral_count': 0,
            'overall_score': 0.0,
            'article_count': 0,
            'recent_trend': 'stable',
            'scored_headlines': []
        }
    
    scored = []
    scores = []
    
    for article in headlines:
        title = article.get('title', '') if isinstance(article, dict) else str(article)
        score = _score_headline(title)
        scores.append(score)
        
        # Classify
        if score > 0.05:
            label = 'positive'
        elif score < -0.05:
            label = 'negative'
        else:
            label = 'neutral'
        
        scored.append({
            'title': title,
            'score': round(score, 3),
            'label': label,
            'source': article.get('source', 'News') if isinstance(article, dict) else 'News',
            'date': article.get('published_date', '') if isinstance(article, dict) else ''
        })
    
    positive_count = sum(1 for s in scores if s > 0.05)
    negative_count = sum(1 for s in scores if s < -0.05)
    neutral_count = len(scores) - positive_count - negative_count
    overall_score = round(sum(scores) / len(scores), 3) if scores else 0.0
    
    # Recent trend: compare first half vs second half of articles
    recent_trend = 'stable'
    if len(scores) >= 4:
        mid = len(scores) // 2
        recent_avg = sum(scores[:mid]) / mid  # More recent (sorted desc by date)
        older_avg = sum(scores[mid:]) / (len(scores) - mid)
        diff = recent_avg - older_avg
        if diff > 0.1:
            recent_trend = 'improving'
        elif diff < -0.1:
            recent_trend = 'declining'
    
    return {
        'positive_count': positive_count,
        'negative_count': negative_count,
        'neutral_count': neutral_count,
        'overall_score': overall_score,
        'article_count': len(scores),
        'recent_trend': recent_trend,
        'scored_headlines': scored
    }


def build_sentiment_features(symbol: str, cutoff_date=None) -> dict:
    """
    Builds sentiment feature dict for a stock, ready to merge into the feature pipeline.
    
    Returns dict with keys:
        Sentiment_Score, Sentiment_Positive, Sentiment_Negative,
        Sentiment_ArticleCount, Sentiment_Trend_Improving
    """
    from src.data.news_fetcher import fetch_news, fetch_news_before_date
    
    if cutoff_date:
        headlines = fetch_news_before_date(symbol, cutoff_date, days_back=7)
    else:
        headlines = fetch_news(symbol, days_back=7)
    
    sentiment = analyze_sentiment(headlines)
    
    # Convert to numeric features
    total = max(sentiment['article_count'], 1)
    features = {
        'Sentiment_Score': sentiment['overall_score'],
        'Sentiment_Positive': sentiment['positive_count'] / total,
        'Sentiment_Negative': sentiment['negative_count'] / total,
        'Sentiment_ArticleCount': min(sentiment['article_count'] / 10.0, 3.0),  # Normalize
        'Sentiment_Trend_Improving': 1.0 if sentiment['recent_trend'] == 'improving' else (
            -1.0 if sentiment['recent_trend'] == 'declining' else 0.0
        )
    }
    
    return features


if __name__ == '__main__':
    # Quick test
    test_headlines = [
        {'title': 'Reliance Industries beats quarterly profit estimates, shares surge 3%'},
        {'title': 'Brokerages upgrade Reliance target price after strong Q4 results'},
        {'title': 'Market crash fears: Nifty falls 500 points, Reliance among losers'},
        {'title': 'Reliance announces dividend payout, expansion plans for Jio'},
        {'title': 'Global recession concerns weigh on Indian markets'},
    ]
    
    result = analyze_sentiment(test_headlines)
    print(f"Sentiment Analysis Results:")
    print(f"  Positive: {result['positive_count']}, Negative: {result['negative_count']}, Neutral: {result['neutral_count']}")
    print(f"  Overall Score: {result['overall_score']}")
    print(f"  Trend: {result['recent_trend']}")
    for h in result['scored_headlines']:
        print(f"  [{h['label']:>8}] {h['score']:+.3f}  {h['title'][:70]}")
