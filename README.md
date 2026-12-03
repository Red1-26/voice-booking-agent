# Voice Booking Agent

A French-speaking voice assistant for **Le Peigne Lunaire**, a fictional hair salon.

You talk to it from your browser. It first tells you that it is an AI, then answers your questions
about the salon: opening hours, services, prices and stylists. Booking appointments comes next.

> **Demo project.** The salon is fictional and no real customer data is used.

## How it works

Your voice → Deepgram speech recognition → Claude Haiku 5.5 → Deepgram speech synthesis → your
speakers.

## Try it

```bash
make setup            # install
cp .env.example .env  # then add your Anthropic and Deepgram keys
make dev              # then open http://127.0.0.1:7860
```

## License

MIT
