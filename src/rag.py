"""
rag.py
Main entry point of the RAG system.
Responsible for loading configuration, system initialization and startup.
"""
import argparse
from indexing_pipeline import start_indexing_pipeline
from retrieval_pipeline import start_retrieval_pipeline


def main():
    """
    Main entry point of the RAG pipeline
    """
    parser = argparse.ArgumentParser(description="Mini RAG system")

    parser.add_argument(
        "-i", "--indexing", required=False, action="store_true",
        help="Start with Indexing Pipeline mode"
    )
    parser.add_argument(
        "-r", "--retrieval", required=False, action="store_true",
        help="Start with Retrieval & Generation Pipeline"
    )
    parser.add_argument(
        "-f", "--file", type=str, required=False,
        help="File path for input document"
    )
    # query is a list [], which stores all non-dash arguments
    parser.add_argument(
        "query", nargs="*",
        help="Query string, non-dash arguments"
    )
    args = parser.parse_args()

    # start indexing pipeline
    if args.indexing:
        # Currently, Only one file upload is supported per launch.
        # Will support looping to upload an unlimited number of files in the future. probably in phase 2
        if not args.file:
            parser.error(
                "When -i / --indexing is present, you must also provide -f / --file"
            )
        start_indexing_pipeline(args.file)

    # start retrieval pipeline
    elif args.retrieval:
        # generate the query if provided
        query = " ".join(args.query)
        start_retrieval_pipeline(query)
    # Currently, not support default mode without specify -i or -r
    else:
        # running 2 pipeline in the same process
        while True:
            try:
                line = input("> ")
                # exit when input 'exit'
                if line.strip() == "exit":
                    break
            # exit when input ctrl + D
            except EOFError:
                break

            # match -i to launch in indexing pipeline
            if line.strip().startswith("-i"):
                filename = line.strip()[3:]
                start_indexing_pipeline(filename)
            else:
                # else, running retrieval pipeline
                query = line.strip()
                start_retrieval_pipeline(query)

    print("Goodbye!")


if __name__ == "__main__":
    main()
