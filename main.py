import logging
import asyncio
from utils.logging_setup import setup_logging
from core.stream_pool import StreamPool
from services.audio_streamer import AudioStreamer
from dotenv import load_dotenv
import warnings

load_dotenv()
warnings.filterwarnings("ignore")


# Entry point
async def main(debug: bool = False):
    setup_logging(debug=debug)
    logger = logging.getLogger("bedrock_stream.main")
    logger.info("Application starting — debug=%s", debug)

    # StreamPool owns all Bedrock stream lifecycle (keep-warm + reconnect)
    pool = StreamPool(model_id="amazon.nova-2-sonic-v1:0", region="us-east-1")

    loop = asyncio.get_running_loop()

    # Open the active Bedrock stream and init PyAudio in parallel
    audio_streamer, _ = await asyncio.gather(
        asyncio.to_thread(lambda: AudioStreamer(pool, loop=loop)),
        pool.start(),
    )

    logger.info("Ready — entering streaming loop")
    try:
        await audio_streamer.start_streaming()
    except KeyboardInterrupt:
        logger.info("KeyboardInterrupt — shutting down")
        print("\nInterrupted.")
    except Exception as exc:
        logger.exception("Unexpected error: %s", exc)
    finally:
        await audio_streamer.stop_streaming()
        logger.info("Application exited cleanly")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Nova Sonic Python Streaming (optimised)")
    parser.add_argument("--debug", action="store_true", help="Enable debug logging")
    args = parser.parse_args()

    try:
        asyncio.run(main(debug=args.debug))
    except Exception as exc:
        logging.getLogger("bedrock_stream").exception("Fatal error: %s", exc)
        print(f"Fatal error: {exc}")
        if args.debug:
            import traceback
            traceback.print_exc()