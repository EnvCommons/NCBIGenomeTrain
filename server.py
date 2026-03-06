from openreward.environments import Server

from ncbigenometrain import NCBIGenomeTrain

if __name__ == "__main__":
    server = Server([NCBIGenomeTrain])
    server.run()
