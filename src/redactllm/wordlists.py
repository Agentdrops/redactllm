"""Word lists for rule-based name and address detection (India first).

Everything here is lowercase. The lists are deliberately modest: they are cues that work together
with context rules, not a dictionary. Extend them at runtime with ``redactllm.add_names()``.
"""

from __future__ import annotations


def _words(s: str) -> frozenset:
    return frozenset(w.strip().lower() for w in s.split() if w.strip())


# --------------------------------------------------------------------------- people

# Common Indian given names across regions. Names that are also everyday English words
# (e.g. "Sunny", "Deep", "Joy") are left out on purpose to keep false positives down.
FIRST_NAMES = _words(
    """
    aarav aarti aakash abhay abhijit abhilash abhinav abhishek aditi aditya ajay ajit akhil akshay
    alok amit amita amitabh amol amrita anand anant ananth anantha anil anita anjali anjana ankit
    ankita ankur anup anupam anuradha anusha aparna archana arjun arun aruna arvind asha ashish
    ashok ashwin atul avinash ayesha ayush balaji bharat bhavana bhavna bhavya chaitanya chandan
    chandra chetan chirag darshan deepa deepak deepika devendra dhananjay dharmendra dhruv
    dilip dinesh divya durgesh farhan farida fatima ganesh gaurav gautam geeta geetha girish gita
    gopal govind gulshan gurpreet hari harish harsh harsha hemant hema himanshu imran indira irfan
    ishaan ishita jagdish jai jaya jayant jayesh jitendra jyoti kabir kalpana kamal kamala kamlesh
    karan karthik kartik kavita kavitha kavya keshav kiran kishore krishna krishnan kunal lakshmi
    lalit lata madhav madhu madhuri mahesh manish manisha manoj meena meera mehul mohan mohammed
    mohammad mohit monika mukesh murali nagaraj naveen navin neelam neha nikhil nilesh nisha
    nitin nithya pallavi pankaj paras parth parvati pavan pooja prabhu pradeep prakash pramod
    pranav prasad prashant pratik praveen preeti prem priya priyanka rachna radha raghav
    raghu rahul raj raja rajan rajat rajeev rajendra rajesh rajiv rakesh ramesh rani ranjit
    rashmi ravi ravindra rekha rinku ritu rohan rohit roshni ruchi rupa sachin sagar sahil
    sai sameer samir sandeep sangeeta sanjay sanjeev santosh sapna sarita satish saurabh seema
    shalini shankar sharad shashi shekhar shilpa shiva shivam shobha shreya shubham shweta
    siddharth smita sneha sonal sonia srikanth srinivas sriram subhash sudha sudhir suman sumit
    sunil sunita suraj suresh surya sushil sushma swati tanvi tarun tushar uday uma umesh usha
    vaibhav vandana varun vasant venkat venkatesh vidya vijay vijaya vikas vikram vinay vinod
    vipin vishal vishnu vivek yash yashwant yogesh zainab zoya
    abdul ahmed ali anwar arif asif aziz faisal hamid hussain iqbal javed kareem karim khalid
    mary anthony francis john joseph thomas george mathew peter paul maria teresa
    mustafa nasir parveen rafiq rahim rashid riyaz salim sana shabana shahid shakeel tariq yusuf
    amandeep baljit gurdeep gurmeet harjeet harpreet jaspreet manpreet navjot simran sukhwinder
    arumugam balu ganapathy karthikeyan kumaran lakshman muthu palani raman ramya saravanan
    selvam senthil sivakumar subramanian sundar thirumal valli
    """
)

# Common Indian surnames and family names.
SURNAMES = _words(
    """
    agarwal aggarwal ahluwalia ahuja arora babu bajwa banerjee bansal basu bhatia bhatt bhattacharya
    bhosale bose chakraborty chatterjee chauhan chaudhary chaudhry chopra choudhary das dasgupta
    desai deshmukh deshpande dey dhillon dixit dubey dutta gandhi ghosh gill goel gowda goyal grewal
    gupta hegde iyengar iyer jain jha joshi kapoor kaur khan khanna kohli krishnamurthy kulkarni
    kumar kumari lal malhotra malik mehta menon mishra mukherjee murthy nair naidu nambiar narayan
    narayanan pandey pandit patel patil pillai prasad qureshi rai raju rana rao rathore reddy
    saini saxena sen sengupta seth sethi shah shaikh sharma shetty shinde shukla siddiqui singh
    sinha sood srivastava subramaniam subramanian sundaram swamy thakur tiwari trivedi tripathi
    upadhyay varma venkataraman verma yadav ansari chandra chettiar gounder kamath kini mallya
    naik pai sawant thakkar bhandari rawat negi bisht kashyap pathak
    d'souza dsouza fernandes pereira rodrigues gomes dsilva d'silva varghese kurian cherian
    """
)

# Honorifics and titles that precede a name. Matched case-insensitively, with an optional dot.
HONORIFICS = (
    "mr",
    "mrs",
    "ms",
    "miss",
    "mx",
    "dr",
    "prof",
    "shri",
    "shree",
    "sri",
    "smt",
    "srimati",
    "shrimati",
    "kumari",
    "kum",
    "sushri",
    "thiru",
    "thirumathi",
    "selvi",
    "janab",
    "begum",
    "sardar",
    "adv",
    "advocate",
    "capt",
    "col",
    "maj",
    "gen",
    "lt",
)

# Everyday words that never start or continue a name or a street name: pronouns, prepositions,
# verbs, greetings, calendar words. Name runs and address fragments stop at these.
FUNCTION_WORDS = _words(
    """
    a an the this that these those it its i i'm im me my mine we our you your he she his her they
    them their who what when where why how which and or but if so of to in on at by for from with
    as is am are was were be been being do does did have has had will would can could should may
    might must not no yes ok okay hi hello hey dear thanks thank please regards sir madam maam
    sincerely best kind warm good morning evening afternoon night bye welcome sorry also just only
    call contact email mail message send tell ask meet visit talk speak reach write ping text
    whatsapp ring dial pay transfer deliver ship book order cancel check confirm update add remove
    help need want get give take make let see note live lives living stay staying address near opp
    monday tuesday wednesday thursday friday saturday sunday january february march april may june
    july august september october november december today tomorrow yesterday
    """
)

# Organisation and place words. A capitalised run followed by one of these ("Rajiv Gandhi
# Hospital", "Krishna Temple") names a place, not a person.
ORG_PLACE_WORDS = _words(
    """
    bank branch account card loan insurance policy limited ltd pvt private inc llp corp company
    group services solutions technologies tech systems industries enterprises foundation trust
    hospital clinic school college university institute academy station airport stadium temple
    mandir masjid church gurudwara ashram mission puja jayanti navami chaturthi janmashtami
    diwali holi eid river lake hill hills park garden gardens circle chowk market bazaar mall
    team support customer service care desk office department ministry government govt
    hall auditorium theatre cinema hotel restaurant cafe store stores mart
    """
)

# Words that are never part of a person's name.
NOT_NAME = (
    FUNCTION_WORDS
    | ORG_PLACE_WORDS
    | _words(
        """
        mr mrs ms miss dr prof shri sri smt ji sahab sahib saheb bhai behen didi anna akka garu
        india indian bharat hindi english
        aadhaar aadhar pan gst gstin upi ifsc passport voter id number
        """
    )
)

# --------------------------------------------------------------------------- addresses

# Words that end a street, area or building name: "MG Road", "Indira Nagar", "Sai Residency".
ADDRESS_SUFFIXES = _words(
    """
    road rd street st marg path lane gali galli cross main avenue ave highway bypass
    nagar colony layout enclave vihar puram pura pet peth bagh ganj abad wadi wada halli palya
    palli palayam pakkam guda gudi kunj kuppam mohalla mohallah basti chawl
    extension extn ext block sector phase stage ward pocket
    society apartment apartments apts residency residence residences towers tower heights
    complex plaza arcade chambers estate estates villas villa enclave mansion bhawan bhavan niwas
    nivas sadan kutir floor
    village taluk taluka tehsil tahsil mandal district dist circle division
    """
)

# Glued suffixes inside one word: "Jayanagar", "Kilpauk"-style names are not covered, but these are.
ADDRESS_GLUED_SUFFIXES = (
    "nagar",
    "puram",
    "pura",
    "pet",
    "peth",
    "abad",
    "ganj",
    "wadi",
    "halli",
    "palya",
    "palli",
    "palayam",
    "pakkam",
    "guda",
    "kuppam",
    "colony",
    "vihar",
)

# Words that introduce the number of a flat, house or plot: "Flat 302", "H.No 12-3-456".
ADDRESS_UNITS = (
    r"flat(?:\s*no)?",
    r"house(?:\s*no)?",
    r"h\.?\s*no",
    r"door(?:\s*no)?",
    r"d\.?\s*no",
    r"plot(?:\s*no)?",
    r"apt",
    r"apartment",
    r"room(?:\s*no)?",
    r"shop(?:\s*no)?",
    r"unit",
    r"villa",
    r"bungalow",
    r"quarter(?:\s*no)?",
    r"qtr(?:\s*no)?",
    r"site(?:\s*no)?",
    r"survey(?:\s*no)?",
    r"khasra(?:\s*no)?",
    r"ward(?:\s*no)?",
    r"gali(?:\s*no)?",
)

# Major Indian cities and towns (and their older names).
CITIES = _words(
    """
    mumbai bombay delhi newdelhi bengaluru bangalore hyderabad secunderabad ahmedabad chennai madras
    kolkata calcutta pune poona surat jaipur lucknow kanpur nagpur indore thane bhopal visakhapatnam
    vizag patna vadodara baroda ghaziabad ludhiana agra nashik nasik faridabad meerut rajkot varanasi
    banaras srinagar aurangabad dhanbad amritsar navi allahabad prayagraj ranchi howrah coimbatore
    jabalpur gwalior vijayawada jodhpur madurai raipur kota guwahati chandigarh solapur hubli
    dharwad mysuru mysore tiruchirappalli trichy bareilly aligarh tiruppur gurgaon gurugram moradabad
    jalandhar bhubaneswar salem warangal thiruvananthapuram trivandrum bhiwandi saharanpur
    gorakhpur guntur bikaner amravati noida jamshedpur bhilai cuttack firozabad kochi cochin
    ernakulam bhavnagar dehradun durgapur asansol nanded kolhapur ajmer gulbarga kalaburagi jamnagar
    ujjain siliguri jhansi jammu mangaluru mangalore erode belgaum belagavi tirunelveli gaya
    udaipur kozhikode calicut thrissur vellore puducherry pondicherry shimla panaji margao
    gangtok shillong imphal aizawl agartala kohima itanagar dispur haridwar rishikesh mathura
    nellore kurnool tirupati kakinada rajahmundry karimnagar nizamabad davangere shivamogga
    shimoga tumakuru tumkur hosur thanjavur dindigul nagercoil kannur kollam alappuzha palakkad
    """
)

STATES = _words(
    """
    andhra arunachal assam bihar chhattisgarh goa gujarat haryana himachal jharkhand karnataka
    kerala madhya maharashtra manipur meghalaya mizoram nagaland odisha orissa punjab rajasthan
    sikkim tamil tamilnadu telangana tripura uttar uttarakhand uttaranchal bengal ladakh
    lakshadweep andaman nicobar
    """
)
