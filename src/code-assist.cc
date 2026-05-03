// Code-Assist library
//   - simple filter for AI integration into IDEs (e.g., geany)
//
// Copyright (c) 2025, Lawrence Livermore National Security, LLC.
// All rights reserved.  LLNL-CODE-2001821
//
// License: SPDX BSD 3-Clause "New" or "Revised" License
//          see LICENSE file for details
//
// Authors: pirkelbauer2,liao6 (at) llnl.gov

#include <iostream>
#include <cstdlib>
#include <fstream>
#include <filesystem>
#include <string>
#include <chrono>
#include <ctime>
#include <boost/json.hpp>
#include <boost/utility/string_view.hpp>
#include <boost/algorithm/string.hpp>

#include "llmtools.hpp"

using StringView = boost::string_view;


struct CoderData
{
  std::string code               = {};
  std::string prompt             = {};
  std::string langMarker         = "";
  bool        followup           = false;
};

struct Settings
{
  llmtools::Settings       tools;
  std::string              systemMsg    = "You are a compiler expert and an experienced C++ programmer.";
  std::string              langMarker   = "cpp";
  std::string              historyFile  = "query.json";
  std::string              provider     = "claude";
  std::vector<std::string> configFiles  = {};
  bool                     printConfig  = false;
  bool                     help         = false;
};

struct LineOptions
{
  std::string systemMsg;
  std::string langMarker;
  bool        returnFullResponse = false;
  bool        echoInput          = false;
};


[[maybe_unused]]
std::ostream&
operator<<(std::ostream& os, const LineOptions& lopt)
{
  return os << "lang=" << lopt.langMarker << ", returnFullResponse=" << lopt.returnFullResponse;
}

std::string parseLineStr(StringView line, std::string lopt, StringView opt)
{
  // Search for the option in the line
  size_t pos = line.find(opt);
  if (pos == StringView::npos)
    return lopt;

  // Skip the option name to find the value
  pos += opt.length();

  // Find the opening quote
  size_t startQuote = line.find("\"", pos);
  if (startQuote == StringView::npos)
    return lopt;

  // Start after the opening quote
  startQuote += 1;

  // Parse the string, handling escaped quotes (Ada style)
  std::string result;
  size_t      i = startQuote;
  bool        done = false;

  while (!done && i < line.length())
  {
    // Check for quote
    if (line[i] == '"')
    {
      // Check if it's a double quote (Ada style: "" -> ")
      if (i + 1 < line.length() && line[i + 1] == '"')
      {
        result += '"';  // Add a single quote to the result
        i += 2;          // Skip both quotes
      }
      else
      {
        // End of the string
        done = true;
        ++i;
      }
    }
    else
    {
      // Regular character
      result += line[i];
      ++i;
    }
  }

  // If we found a proper string value, return it
  if (done)
    return result;

  // If we didn't find a proper terminating quote, return the original value
  return lopt;
}


/// checks if the line contains the option and returns the option value
std::string
parseLineOpt(StringView line, std::string lopt, StringView opt)
{
  if (std::size_t pos = line.find(opt); pos != StringView::npos)
  {
    std::size_t lim = line.find_first_of(" \n", pos+opt.size());
    if (lim == StringView::npos) lim = line.size();

    lopt = std::string(line.begin() + pos+opt.size(), line.begin() + lim);
  }

  return lopt;
}

bool
parseLineOpt(StringView line, bool lopt, StringView opt)
{
  if (std::size_t pos = line.find(opt); pos != StringView::npos)
  {
    std::size_t lim = line.find_first_of(" \n", pos+opt.size());
    if (lim == StringView::npos) lim = line.size();

    std::string choice = std::string(line.begin() + pos+opt.size(), line.begin() + lim);
    boost::to_lower(choice);

    lopt = (  choice == "true"
           || choice == "t"
           || choice == "on"
           || choice == "1"
           );
  }

  return lopt;
}


LineOptions
parseLineOptions(StringView line, LineOptions lopts)
{
  lopts.langMarker         = parseLineOpt(line, std::move(lopts.langMarker),         " lang=");
  lopts.returnFullResponse = parseLineOpt(line, std::move(lopts.returnFullResponse), " raw=");
  lopts.systemMsg          = parseLineStr(line, std::move(lopts.systemMsg),          " sys=");
  lopts.echoInput          = parseLineOpt(line, std::move(lopts.echoInput),          " echo=");

  return lopts;
}

LineOptions
parseLines(const std::string& history, LineOptions lopt)
{
  // Construct the filename by appending ".lines" to history
  std::string   filename = history + ".lines";

  // Check if the file exists
  std::ifstream is{filename};
  if (is.is_open())
  {
    std::string line;

    while (std::getline(is, line))
    {
      lopt = parseLineOptions(line, std::move(lopt));
    }
  }

  return lopt;
}


LineOptions
toLineOptions(const Settings& settings)
{
  LineOptions res{ settings.systemMsg, settings.langMarker };

  return parseLines(settings.historyFile, res);
}



/// reads input stream \p is until end into CoderData representation.
/// \param  is the input stream
/// \result generated CoderData object
/// \details
///    extractCodeData reads from \p is until it finds one of two strings
///    at the beginning of a line. This data is stored in CoderData::code.
///    The two delimiters are: INITIAL_PROMPT, ---, and FOLLOW_UP, +++.
///    If the delimiter is FOLLOW_UP CoderData::followup is set to true,
///    otherwise it remains false.
///    Any text that comes after the delimter is stored in CoderData::prompt.
std::tuple<CoderData, LineOptions>
processInputStream(std::istream& is, std::ostream& os, LineOptions lopt)
{
  CoderData res;

  const std::string  INITIAL_PROMPT = "---";
  const std::string  FOLLOW_UP      = "+++";

  std::ostringstream codeStream;
  std::string        line;
  std::string        opts;
  const std::string* delimiterFound = nullptr;

  // parse code section
  while (!delimiterFound)
  {
    if (!std::getline(is, line))
      throw std::runtime_error{"Invalid Prompt Formatting"};

    line.append("\n");

    if (line.rfind(INITIAL_PROMPT, 0) == 0)
    {
      delimiterFound = &INITIAL_PROMPT;
      lopt = LineOptions{};
    }
    else if (line.rfind(FOLLOW_UP, 0) == 0)
    {
      delimiterFound = &FOLLOW_UP;
      res.followup = true;
    }
    else
      res.code += line;
  }

  // parse line settings
  while (delimiterFound)
  {
    lopt = parseLineOptions(line, std::move(lopt));
    opts += line;

    if (std::getline(is, line) && (line.rfind(*delimiterFound, 0) == 0))
      line.append("\n");
    else
      delimiterFound = nullptr;
  }

  // parse prompt
  do
  {
    line.append("\n");
    res.prompt += line;
  } while (std::getline(is, line));

  if (lopt.echoInput)
    os << res.code << opts << res.prompt << std::endl;

  return { res, lopt };
}

llmtools::ConversationHistory
prepareConversationHistory(const Settings& settings, const LineOptions& lopt, const CoderData& data)
{
  if (data.followup)
  {
    llmtools::ConversationHistory res{llmtools::readJsonFile(settings.tools.historyFile())};

    res.appendPrompt(data.prompt);
    return res;
  }

  std::stringstream             codeStream(data.code);
  llmtools::ConversationHistory res(settings.tools, lopt.systemMsg);
  std::string                   prompt = fileToMarkdown(lopt.langMarker, codeStream, llmtools::SourceRange::all());

  prompt += '\n';
  prompt += data.prompt;

  res.appendPrompt(std::move(prompt));
  return res;
}

llmtools::ConversationHistory
queryResponse(const Settings& settings, llmtools::ConversationHistory history)
{
  const bool NO_RESPONSE_FOR_TESTING = false;

  if (NO_RESPONSE_FOR_TESTING)
  {
    std::cerr << "noqueryResponse" << history << std::endl;
    return history;
  }

  return llmtools::queryResponse(settings.tools, std::move(history));
}

void
storeState(const Settings& settings, const LineOptions& lopt, const llmtools::ConversationHistory& history)
{
  {
    std::ofstream histFile{settings.tools.historyFile()};

    histFile << history << std::endl;
  }

  {
    std::string   filename = settings.historyFile + ".lines";
    std::ofstream lineFile{filename};

    lineFile << " lang=" << lopt.langMarker
             << " raw="  << lopt.returnFullResponse
             << " echo=" << lopt.echoInput
             << std::endl;
  }
}

void
printResponse(std::ostream& os, const Settings&, const llmtools::ConversationHistory& history, const LineOptions& lopt)
{
  if (lopt.returnFullResponse)
  {
    os << history.lastEntry()
       << std::endl;

    return;
  }

  for (const llmtools::CodeSection& code : llmtools::extractCodeSections(history.lastEntry()))
    os << llmtools::CodePrinter{code.code()}
       << std::endl;
}

Settings
parseConfigFile(std::string_view configFileName, Settings settings)
{
  try
  {
    Settings             config = settings;

    boost::json::value   cnf    = llmtools::readJsonFile(std::string(configFileName));
    boost::json::object& cnfobj = cnf.as_object();

    config.tools = llmtools::settings(cnfobj["tools"].as_object(), config.tools);

    config.systemMsg   = llmtools::loadField(cnfobj, "systemMsg",   config.systemMsg);
    config.langMarker  = llmtools::loadField(cnfobj, "langMarker",  config.langMarker);
    config.historyFile = llmtools::loadField(cnfobj, "historyFile", config.historyFile);
    config.provider    = llmtools::loadField(cnfobj, "provider",    config.provider);

    config.tools.historyFile() = config.historyFile;

    settings = config;
  }
  catch (const std::runtime_error& err)
  {
    std::cerr << "Error in config file: " << configFileName
              << std::endl
              << err.what()
              << std::endl;
  }
  catch (...)
  {
    std::cerr << "Unknown error in config file: " << configFileName
              << std::endl;
  }

  return settings;
}

void
unparseConfigFile(std::ostream& os, const Settings& settings)
{
  os << "{"
     << "\n  \"tools\":"
     << "\n     {"
     << llmtools::SettingsJsonFieldWriter{settings.tools, 8}
     << "\n     },"
     << "\n  \"systemMsg\":\"" << settings.systemMsg << "\","
     << "\n  \"langMarker\":\"" << settings.langMarker << "\","
     << "\n  \"historyFile\":\"" << settings.historyFile << "\","
     << "\n  \"provider\":\"" << settings.provider << "\""
     << "\n}"
     << std::endl;
}


/// Functor processing command line arguments
struct CommandLineArgumentParser
{
  void operator()(std::string_view arg)
  {
    if (arg.rfind(phelp, 0) != std::string::npos)
      opts.help = true;
    else if (arg.rfind(pconfigFile, 0) != std::string::npos)
      opts = parseConfigFile(arg.substr(pconfigFile.size()), std::move(opts));
    else if (arg.rfind(pprovider, 0) != std::string::npos)
      opts.provider = arg.substr(pprovider.size());
    else if (arg.rfind(pmodel, 0) != std::string::npos)
      opts.tools.modelName() = arg.substr(pmodel.size());
    else if (arg.rfind(plang, 0) != std::string::npos)
      opts.langMarker = arg.substr(plang.size());
    else if (arg.rfind(phistoryFile, 0) != std::string::npos)
      opts.tools.historyFile() = opts.historyFile = arg.substr(phistoryFile.size());
    else if (arg.rfind(pprintConfig, 0) != std::string::npos)
      opts.printConfig = true;
    else if (arg.rfind(pmodelConfig, 0) != std::string::npos)
      opts.configFiles.emplace_back(arg.substr(pmodelConfig.size()));
  }

  operator Settings() && { return std::move(opts); }

  Settings opts;

  static const std::string pconfigFile;
  static const std::string pprovider;
  static const std::string pmodel;
  static const std::string plang;
  static const std::string phistoryFile;
  static const std::string pprintConfig;
  static const std::string pmodelConfig;
  static const std::string phelp;
};

const std::string CommandLineArgumentParser::pconfigFile  = "--config=";
const std::string CommandLineArgumentParser::pprovider    = "--provider=";
const std::string CommandLineArgumentParser::pmodel       = "--model=";
const std::string CommandLineArgumentParser::plang        = "--lang=";
const std::string CommandLineArgumentParser::phistoryFile = "--history-file=";
const std::string CommandLineArgumentParser::pprintConfig = "--print-config";
const std::string CommandLineArgumentParser::pmodelConfig = "--model-file=";
const std::string CommandLineArgumentParser::phelp        = "--help";



Settings parseArguments(const std::vector<std::string>& args)
{
  return std::for_each( std::next(args.begin()), args.end(),
                        CommandLineArgumentParser{}
                      );
}

bool initialized(const Settings& settings)
{
  Settings defaultSettings;

  return settings.tools.exec() != defaultSettings.tools.exec();
}

[[noreturn]]
void help(std::ostream& os, const std::vector<std::string>& args)
{
  Settings defaults;

  os << args.front() << " {args} <CIN >COUT"
     << "\n  AI assistant that can be used from IDEs that support external code reformatting tools."
     << "\n  * prompts an AI model with text received on cin."
     << "\n    the text follows the following formatting"
     << "\n      code.."
     << "\n      sep(*)"
     << "\n      query"
     << "\n    where sep is either --- for a new query, or +++ for a follow up prompt"
     << "\n    a new prompt starts with an empty conversation history,"
     << "\n    whereas a follow-up prompt includes the previous conversation history."
     << "\n    - the separators can contain parameters, such as"
     << "\n        lang=LANG  LANG the markdown marker for the code section [default: cpp]"
     << "\n        raw=B      B    flag indicating whether the whole response should be returned [default: false - just code]"
     << "\n        echo=B     B    flag indicating whether the input should be echoed on the output [default: false]"
     << "\n        sys=\"MSG\"  MSG overrides system message (ignored on follow-up)"
     << "\n                   [default: \"" << defaults.systemMsg << "\"]"
     << "\n  * returns the code form the response on cout."
     << "\n"
     << "\n  arguments:"
     << "\n    " << CommandLineArgumentParser::pconfigFile << "file"
     << "\n    " << CommandLineArgumentParser::pprovider << "provider"
     << "\n    " << CommandLineArgumentParser::pmodel << "model"
     << "\n    " << CommandLineArgumentParser::plang << "lang"
     << "\n    " << CommandLineArgumentParser::phistoryFile << "file"
     << "\n    " << CommandLineArgumentParser::pprintConfig
     << "\n    " << CommandLineArgumentParser::pmodelConfig << "file"
     << "\n    " << CommandLineArgumentParser::phelp
     << std::endl;

  exit(0);
}


Settings configure(std::vector<std::string> args)
{
  Settings res = parseArguments(args);

  if (res.help)
    help(std::cout, args);

  if (!initialized(res))
  {
    llmtools::Configurations toolsConfig = llmtools::initializeWithDefault();

    for (const std::string& configFileName: res.configFiles)
      toolsConfig = llmtools::initializeWithConfigFile(configFileName, std::move(toolsConfig));

    res.tools               = llmtools::configure(toolsConfig, res.provider, res.tools.modelName());
    res.tools.historyFile() = res.historyFile;
  }

  if (res.printConfig)
    unparseConfigFile(std::cout, res);

  return res;
}



int main(int argc, char* argv[])
{
  Settings settings = configure(std::vector<std::string>(argv, argv+argc));

  if (settings.printConfig)
    return 0;

  auto [coderdata, lineOptions] = processInputStream(std::cin, std::cout, toLineOptions(settings));
  llmtools::ConversationHistory history = prepareConversationHistory(settings, lineOptions, coderdata);

  history = queryResponse(settings, std::move(history));

  storeState(settings, lineOptions, history);
  printResponse(std::cout, settings, history, lineOptions);
  return 0;
}


#if TEST_PROMPT

/// prints a standard hello world message to \p os
void helloWorld(std::ostream& os);

--- echo=1

Implement the C++ function.

#endif /* TEST_PROMPT */
