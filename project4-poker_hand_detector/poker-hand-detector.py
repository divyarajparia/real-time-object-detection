def findPokerHand(hand):
    # print(hand)
    ranks = []
    suits = []

    for card in hand:
        print(card[0])

    return 0

if __name__ == "__main__":
    findPokerHand(["AH", "KH", "QH", "JH", "10H"]) #Royal Flush
    findPokerHand(["QC", "JC", "10C", "9C", "8C"]) #Straight  Flush
    

