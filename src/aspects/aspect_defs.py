"""Aspect names, seed phrases (to name clusters) and keyword lists (baseline)."""

# Short example sentences for each aspect. The cluster centroid is compared to
# the average embedding of these.
SEED_PHRASES = {
    "sound": [
        "The sound quality is great", "Amazing bass and clear highs",
        "The audio sounds muddy and tinny", "Music sounds crisp and detailed",
        "Volume does not get loud enough",
    ],
    "comfort": [
        "Very comfortable to wear for hours", "They hurt my ears after a while",
        "They fall out of my ears when I run", "Too tight on my head",
        "Fits well and feels light",
    ],
    "battery": [
        "The battery lasts all day", "Battery life is short",
        "It takes a long time to charge", "Charging case runs out quickly",
    ],
    "build": [
        "They broke after two months", "Feels cheap and flimsy plastic",
        "Very sturdy and well built", "The cable stopped working",
        "One side stopped working", "They lasted six months before they quit working",
        "Still going strong after two years of daily use",
    ],
    "price": [
        "Great value for the money", "Too expensive for what you get",
        "Worth every penny", "Cheap price compared to other brands",
        "Not worth the money", "Good quality for the price",
    ],
    "shipping": [
        "The package arrived late", "Shipping was fast",
        "The box was damaged when it arrived", "The seller sent me a used item",
        "Amazon gave me a refund and replacement",
    ],
    "connectivity": [
        "Bluetooth keeps disconnecting", "Easy to pair with my phone",
        "The connection drops when I walk away", "Pairs quickly with my laptop",
    ],
    "noise_cancelling": [
        "Noise cancelling blocks out everything", "Good noise isolation on the plane",
        "The noise cancellation is weak",
    ],
    "mic": [
        "The microphone is bad for phone calls", "People can hear me clearly on calls",
        "The mic picks up a lot of background noise",
    ],
    "controls": [
        "The touch controls are too sensitive", "The buttons are hard to press",
        "I keep pausing the music by accident when I adjust them",
    ],
    # Kept short and free of aspect words on purpose. When this list had
    # "Waste of money" in it, whole price and durability clusters got
    # called "general".
    "general": [
        "I love them", "Great product, would recommend", "Five stars",
        "My son loves them", "Bought these as a gift", "Do not buy",
    ],
}

# Fold the finer semantic aspects into the 7 evaluation labels. Generic
# praise has no specific aspect, so it counts as "other".
TO_EVAL = {
    "sound": "sound", "comfort": "comfort", "battery": "battery", "build": "build",
    "price": "price", "shipping": "shipping", "connectivity": "other",
    "noise_cancelling": "other", "mic": "other", "controls": "other", "general": "other", "other": "other",
}

# Keyword lists for the baseline. These are the words a person would
# naturally pick for each aspect.
KEYWORDS = {
    "sound": "sound sounds audio bass treble mids highs lows clarity clear crisp volume loud music quiet tinny muddy",
    "comfort": "comfortable comfort uncomfortable fit fits ear ears hurt hurts pain painful tight pressure wear wearing head snug fall falls cushion pads light heavy",
    "battery": "battery charge charging charged charger hours lasts life dies died",
    "build": "build quality durable broke broken break plastic sturdy flimsy cord cable wire hinge cracked solid stopped working",
    "price": "price value money worth cost expensive cheap dollars bucks affordable deal",
    "shipping": "shipping shipped delivery delivered arrived package packaging box seller refund return returned replacement customer service",
    "connectivity": "bluetooth connect connection connected pair pairing paired disconnect disconnects signal range",
    "noise_cancelling": "noise cancelling canceling cancellation anc isolation block blocks",
    "mic": "mic microphone calls call",
    "controls": "controls control touch button buttons tap",
}

# Aspects that are not properties of the headphones themselves. They still
# get shown, but they are not ranked with the product aspects.
NON_PRODUCT = ("shipping", "general", "other")
